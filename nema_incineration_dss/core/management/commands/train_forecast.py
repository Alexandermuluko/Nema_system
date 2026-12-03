from pathlib import Path

import joblib
import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.ml import clean_dataset, read_dataset, train_next_record_regressor


class Command(BaseCommand):
    help = "Train and save a local next-record forecast model without uploading the source data."

    def add_arguments(self, parser):
        parser.add_argument(
            "--source",
            default=str(settings.BASE_DIR / "data" / "output.csv"),
        )
        parser.add_argument("--target", default="aicsa_071")
        parser.add_argument(
            "--algorithm",
            choices=("RANDOM_FOREST", "LINEAR_REGRESSION"),
            default="LINEAR_REGRESSION",
        )
        parser.add_argument("--features", nargs="*", default=None)
        parser.add_argument(
            "--output",
            default=str(
                settings.BASE_DIR
                / "media"
                / "models"
                / "aicsa_071_next_record.joblib"
            ),
        )

    def handle(self, *args, **options):
        source_path = Path(options["source"]).expanduser()
        if not source_path.is_file():
            raise CommandError(f"Dataset file not found: {source_path}")

        try:
            frame = read_dataset(source_path)
        except Exception as exc:
            raise CommandError(f"Could not read the dataset: {exc}") from exc

        target = options["target"]
        cleaned = clean_dataset(frame)
        numeric_columns = cleaned.select_dtypes(include=np.number).columns.tolist()
        if target not in numeric_columns:
            raise CommandError(
                f"Target '{target}' is not a numeric column in the dataset."
            )
        features = options["features"] or [
            column
            for column in numeric_columns
            if column not in {target, "record_time_unix"}
        ]

        try:
            bundle, metrics, _ = train_next_record_regressor(
                frame,
                target,
                features,
                options["algorithm"],
            )
        except (ValueError, TypeError) as exc:
            raise CommandError(f"Model training could not be completed: {exc}") from exc

        bundle["source_dataset"] = source_path.name
        bundle["training_records"] = len(frame)
        bundle["metrics"] = metrics
        artifact_path = Path(options["output"]).expanduser()
        try:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, artifact_path)
        except OSError as exc:
            raise CommandError(f"Could not save model to {artifact_path}: {exc}") from exc

        self.stdout.write(
            self.style.SUCCESS(
                f"Local model saved: {artifact_path}\n"
                f"Dataset: {source_path.name} ({len(frame):,} records)\n"
                f"Forecast target: {target} at the next available record\n"
                f"Algorithm: {options['algorithm']}\n"
                f"MAE: {metrics['MAE']:.6f}\n"
                f"RMSE: {metrics['RMSE']:.6f}\n"
                f"R²: {metrics['R2']:.6f} "
                f"({metrics['R2'] * 100:.2f}% variance explained; "
                "not classification accuracy)\n"
                f"Carry-forward baseline R²: "
                f"{metrics['persistence_baseline_R2']:.6f}\n"
                f"Chronological training/test rows: "
                f"{metrics['training_rows']:,}/{metrics['testing_rows']:,}"
            )
        )
