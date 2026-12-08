import base64
import csv
import io
import json
import logging
import math
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.db.models import Count
from django.http import FileResponse, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse

from .access import admin_required, officer_required, has_role
from .forms import (
    LoginForm,
    MAX_UPLOAD_SIZE,
    OfficerUpdateForm,
    UploadDatasetForm,
    PredictionSettingsForm,
    UserCreateForm,
    column_display_label,
    column_monitoring_limits,
    column_percentage_change_supported,
    column_unit,
)
from .ml import (
    read_dataset,
    clean_dataset,
    train_next_record_regressor,
    predict_next_record,
)
from .models import (
    Dataset,
    MLModel,
    Prediction,
    ProcessingRun,
    Report,
    UserProfile,
    Visualization,
    Workflow,
    AuditEvent,
)

logger = logging.getLogger(__name__)

EMISSION_TAGS = ("aicsa_071", "co_a", "hcl_a", "hf_a", "nox_a", "so2_a")


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def visualization_error_safe(view_func):
    def wrapped(*args, **kwargs):
        try:
            return view_func(*args, **kwargs)
        except Exception:
            logger.exception("Could not generate prediction visualization")
            request = args[0] if args else None
            if request is not None:
                messages.error(
                    request,
                    "Visualization could not be generated. Please retry after checking prediction storage.",
                )
            return redirect("prediction_results")

    return wrapped


def save_chart(fig, prediction_id):
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=150)
    finally:
        plt.close(fig)
    buffer.seek(0)
    try:
        return default_storage.save(
            f"charts/prediction_{prediction_id}/{uuid.uuid4().hex}.png",
            ContentFile(buffer.getvalue()),
        )
    except Exception:
        logger.exception("Could not save visualization chart")
        return None


def build_prediction_advice(
    predicted_value,
    latest_observed,
    metrics=None,
    target="selected parameter",
    features=None,
    limits=None,
):
    limits = limits or column_monitoring_limits(target)
    reviewed_features = [
        column_display_label(feature)
        for feature in (features or [])
        if feature != target and feature != f"{target}__previous_record"
    ]
    predicted_number = finite_number(predicted_value)
    observed_number = finite_number(latest_observed)
    valid_forecast = predicted_number is not None and observed_number is not None
    change = predicted_number - observed_number if valid_forecast else None
    if change is None:
        direction = "Unavailable"
    elif math.isclose(predicted_number, observed_number, rel_tol=1e-6, abs_tol=1e-9):
        direction = "Stable"
    elif change > 0:
        direction = "Increasing"
    else:
        direction = "Decreasing"

    if not valid_forecast:
        summary = (
            f"The forecast for {column_display_label(target)} is unavailable. "
            "Review the recent measurements and confirm the selected target."
        )
        monitoring = "Review the recent measurements and relevant process conditions."
    else:
        target_label = column_display_label(target)
        if direction == "Stable":
            summary = (
                f"The model forecasts {target_label} to remain close to the latest "
                "observed value at the next available record."
            )
        else:
            verb = "increase" if direction == "Increasing" else "decrease"
            summary = f"The model predicts that {target_label} may {verb} at the next available record."

    upper_breach = (
        valid_forecast
        and limits.get("upper") is not None
        and predicted_number > limits["upper"]
    )
    lower_breach = (
        valid_forecast
        and limits.get("lower") is not None
        and predicted_number < limits["lower"]
    )
    if not valid_forecast:
        status = "REVIEW REQUIRED"
    elif upper_breach or lower_breach:
        status = "CAUTION - VERIFY"
    elif direction in {"Increasing", "Decreasing"}:
        status = "MONITOR"
    else:
        status = "INFORMATION"

    if direction in {"Increasing", "Decreasing"}:
        monitoring = (
            "The forecast indicates that closer monitoring may be necessary. "
            "Review the relevant process conditions and compare the next measured "
            "value with this forecast."
        )
    else:
        monitoring = (
            "Continue routine monitoring and review recent measurements and "
            "relevant process conditions."
        )

    process_review = (
        "Review the relevant process conditions"
        + (f": {', '.join(reviewed_features)}." if reviewed_features else ".")
    )
    return {
        "status": status,
        "direction": direction,
        "change": change,
        "summary": summary,
        "monitoring": monitoring,
        "process_review": process_review,
    }


def build_metric_comparison(metrics):
    metrics = metrics or {}
    model_values = {
        "MAE": finite_number(metrics.get("MAE")),
        "RMSE": finite_number(metrics.get("RMSE")),
        "R2": finite_number(metrics.get("R2")),
    }
    baseline_values = {
        "MAE": finite_number(metrics.get("persistence_baseline_MAE")),
        "RMSE": finite_number(metrics.get("persistence_baseline_RMSE")),
        "R2": finite_number(metrics.get("persistence_baseline_R2")),
    }
    comparisons = {}
    for metric, model_value in model_values.items():
        baseline_value = baseline_values[metric]
        if model_value is None or baseline_value is None:
            comparisons[metric] = "Not available"
        elif metric == "R2":
            comparisons[metric] = (
                "Model higher (preferred)"
                if model_value > baseline_value
                else "Baseline higher (preferred)"
                if model_value < baseline_value
                else "Equal"
            )
        else:
            comparisons[metric] = (
                "Model lower (preferred)"
                if model_value < baseline_value
                else "Baseline lower (preferred)"
                if model_value > baseline_value
                else "Equal"
            )

    if not all(
        value is not None
        for value in (*model_values.values(), *baseline_values.values())
    ):
        summary = "A complete model-versus-baseline comparison is not available."
    else:
        model_wins = sum(
            comparisons[metric].startswith("Model")
            for metric in ("MAE", "RMSE", "R2")
        )
        baseline_wins = sum(
            comparisons[metric].startswith("Baseline")
            for metric in ("MAE", "RMSE", "R2")
        )
        if model_wins == 3:
            summary = "The model is better than the carry-forward baseline on all three reported metrics."
        elif baseline_wins == 3:
            summary = "The carry-forward baseline is better on all three reported metrics."
        elif model_wins == 0 and baseline_wins == 0:
            summary = "The model and carry-forward baseline have equal reported metrics."
        else:
            summary = (
                "Results are mixed: compare each error metric and R² separately; "
                "there is no single overall winner across these measures."
            )
    return {
        "summary": summary,
        "is_mixed": summary.startswith("Results are mixed"),
        "rows": [
            {
                "name": metric,
                "model": model_values[metric],
                "baseline": baseline_values[metric],
                "comparison": comparisons[metric],
                "description": {
                    "MAE": "Average absolute forecast error; lower is better.",
                    "RMSE": "Error metric that penalizes larger misses more; lower is better.",
                    "R2": "Variance explained against a mean prediction; higher is better, and negative is possible.",
                }[metric],
            }
            for metric in ("MAE", "RMSE", "R2")
        ],
    }


def build_target_history_preview(dataframe, target, max_points=500):
    if target not in dataframe.columns:
        return []
    values = pd.to_numeric(dataframe[target], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    valid = values.notna()
    if "record_time" in dataframe.columns:
        timestamps = pd.to_datetime(dataframe["record_time"], errors="coerce")
        valid &= timestamps.notna()
        ordered = pd.DataFrame(
            {"value": values[valid], "record_time": timestamps[valid]}
        ).sort_values("record_time", kind="mergesort")
    else:
        ordered = pd.DataFrame({"value": values[valid]})
    if ordered.empty:
        return []
    if len(ordered) > max_points:
        positions = np.linspace(0, len(ordered) - 1, max_points, dtype=int)
        ordered = ordered.iloc[positions]
    preview = []
    for _, row in ordered.iterrows():
        item = {"value": float(row["value"])}
        if "record_time" in ordered.columns:
            item["record_time"] = row["record_time"].strftime("%Y-%m-%d %H:%M:%S")
        preview.append(item)
    return preview


def build_forecast_charts(history, prediction_rows, predicted, target_label, unit, metrics):
    chart_data = []
    if not history:
        history = [
            {"value": row["actual"]}
            for row in prediction_rows
            if row.get("actual") is not None
        ]
    values = [item["value"] for item in history if item.get("value") is not None]
    if not values:
        return chart_data

    def add_chart(title, draw):
        figure, axis = plt.subplots(figsize=(8, 3.2))
        draw(figure, axis)
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        chart_data.append(
            {
                "title": title,
                "image": f"data:image/png;base64,{encoded}",
            }
        )

    recent = values[-80:]
    def draw_forecast(_, axis):
        indices = np.arange(len(recent))
        axis.plot(indices, recent, color="#2675a8", label="Observed historical values")
        axis.scatter([len(recent) - 1], [recent[-1]], color="#185a82", zorder=3)
        axis.plot(
            [len(recent) - 1, len(recent)],
            [recent[-1], predicted],
            color="#d66a36",
            linestyle="--",
            marker="D",
            markersize=6,
            label="Next-record forecast",
        )
        axis.set_title("Recent measurements and next-record forecast")
        axis.set_xlabel("Record order (forecast is next record only)")
        axis.set_ylabel(f"{target_label}{f' ({unit})' if unit else ''}")
        axis.legend(loc="best")

    if finite_number(predicted) is not None:
        add_chart("Recent measurements and next-record forecast", draw_forecast)

    valid_rows = [
        row
        for row in prediction_rows
        if row.get("actual") is not None and row.get("predicted") is not None
    ]
    if valid_rows:
        sample_indices = np.linspace(
            0, len(valid_rows) - 1, min(len(valid_rows), 1200), dtype=int
        )
        sampled = [valid_rows[index] for index in sample_indices]

        def draw_holdout(_, axis):
            indices = np.arange(len(sampled))
            axis.plot(indices, [row["actual"] for row in sampled], label="Actual", color="#2675a8")
            axis.plot(indices, [row["predicted"] for row in sampled], label="Model prediction", color="#d66a36")
            axis.set_title("Chronological holdout: actual vs model prediction")
            axis.set_xlabel("Chronological test record (sampled for display)")
            axis.set_ylabel(f"{target_label}{f' ({unit})' if unit else ''}")
            axis.legend(loc="best")

        add_chart("Chronological holdout: actual vs model prediction", draw_holdout)

    def draw_history(_, axis):
        indices = np.arange(len(history))
        axis.plot(indices, [item["value"] for item in history], color="#2675a8")
        axis.set_title("Historical target trend")
        axis.set_xlabel(
            "Chronological record order"
            if any(item.get("record_time") for item in history)
            else "Record order"
        )
        axis.set_ylabel(f"{target_label}{f' ({unit})' if unit else ''}")

    add_chart("Historical target trend", draw_history)

    baseline_metrics = (
        ("MAE", finite_number(metrics.get("MAE")), finite_number(metrics.get("persistence_baseline_MAE"))),
        ("RMSE", finite_number(metrics.get("RMSE")), finite_number(metrics.get("persistence_baseline_RMSE"))),
        ("R²", finite_number(metrics.get("R2")), finite_number(metrics.get("persistence_baseline_R2"))),
    )
    if all(model is not None and baseline is not None for _, model, baseline in baseline_metrics):
        def draw_comparison(figure, _):
            figure.clear()
            axes = figure.subplots(1, 3)
            for axis, (label, model_value, baseline_value) in zip(axes, baseline_metrics):
                axis.bar(
                    ["Model", "Carry-forward"],
                    [model_value, baseline_value],
                    color=["#2675a8", "#8b91a1"],
                )
                axis.set_title(label)
                axis.set_ylabel("Metric value")
                axis.tick_params(axis="x", labelrotation=25)
                axis.axhline(0, color="#59657a", linewidth=0.8)
                axis.grid(axis="y", alpha=0.2)
            figure.suptitle("Model and carry-forward baseline")

        add_chart("Model and carry-forward baseline comparison", draw_comparison)
    return chart_data


def build_result_presentation_context(
    predicted,
    latest_observed,
    metrics,
    target,
    features,
    prediction_rows,
):
    metrics = metrics or {}
    advice = build_prediction_advice(
        predicted,
        latest_observed,
        metrics,
        target,
        features,
    )
    change = advice["change"]
    percentage_change = None
    percentage_change_note = (
        "Not shown because the parameter's ratio scale is unverified."
    )
    latest_number = finite_number(latest_observed)
    if column_percentage_change_supported(target):
        if latest_number is not None and latest_number > 0:
            percentage_change = (
                change / latest_number * 100 if change is not None else None
            )
            percentage_change_note = None
        else:
            percentage_change_note = (
                "Not meaningful when the latest value is zero, negative, or unavailable."
            )
    unit = column_unit(target)
    history = metrics.get("history_preview") or []
    charts = (
        build_forecast_charts(
            history,
            prediction_rows or [],
            predicted,
            column_display_label(target),
            unit,
            metrics,
        )
        if metrics.get("forecast_horizon_records") == 1
        else []
    )
    return {
        "advice": advice,
        "advice_status_class": (
            advice["status"].lower().replace(" - ", "-").replace(" ", "-")
        ),
        "unit": unit,
        "change": change,
        "percentage_change": percentage_change,
        "percentage_change_note": percentage_change_note,
        "direction": advice["direction"],
        "metric_comparison": build_metric_comparison(metrics),
        "result_charts": charts,
        "evaluation_preview": (prediction_rows or [])[-20:],
        "evaluation_preview_count": min(len(prediction_rows or []), 20),
    }


def load_joblib_file(file_field):
    import joblib

    with file_field.open("rb") as source:
        with tempfile.TemporaryFile() as seekable_file:
            shutil.copyfileobj(source, seekable_file)
            seekable_file.seek(0)
            return joblib.load(seekable_file)


def ensure_profile(user):
    profile, _ = UserProfile.objects.get_or_create(
        user=user,
        defaults={
            "role": UserProfile.ROLE_ADMIN if user.is_superuser else UserProfile.ROLE_OFFICER
        },
    )
    legacy_roles = {
        "OFFICER": UserProfile.ROLE_OFFICER,
        "ADMIN": UserProfile.ROLE_ADMIN,
    }
    if profile.role in legacy_roles:
        profile.role = legacy_roles[profile.role]
        profile.save(update_fields=["role"])
    return profile

def is_admin(user):
    return has_role(user, UserProfile.ROLE_ADMIN)


def get_workflow(user):
    workflow = Workflow.objects.filter(user=user).first()
    if workflow is None:
        workflow = Workflow.objects.create(user=user, completed_stage=-1)
    return workflow


def record_audit(actor, action, entity_type, entity_id=None, details=None):
    AuditEvent.objects.create(
        actor=actor,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        details=details or {},
    )


def validate_dataset_columns(df):
    mapping_file = settings.BASE_DIR / "config" / "column_mapping.json"
    with mapping_file.open(encoding="utf-8") as source:
        mapping = json.load(source)
    headers = {str(column).strip() for column in df.columns}
    process_tags = set(mapping) - {"record_time"}
    recognized_tags = headers & process_tags
    missing_time = "record_time" not in headers
    if missing_time or len(recognized_tags) < 2:
        missing = ["record_time"] if missing_time else []
        raise ValueError(
            "Dataset must include record_time and at least two configured process-tag columns. "
            f"Recognized process tags: {len(recognized_tags)}."
        )
    return True


def stage_required(stage):
    def decorator(view_func):
        def wrapped(request, *args, **kwargs):
            workflow = get_workflow(request.user)
            if workflow.completed_stage < stage:
                next_stage = workflow.completed_stage + 1
                destinations = {
                    0: ("upload", "Please upload a dataset first."),
                    1: ("data_preview", "Preview and validate your dataset first."),
                    2: ("preprocess", "Prediction is not available yet. Please complete data preprocessing first."),
                    3: ("predict", "Select a model and prediction features first."),
                    4: ("prediction_results", "Complete prediction before continuing."),
                    5: ("visualize", "View the prediction visualization before generating a report."),
                }
                route, message = destinations.get(next_stage, ("dashboard", "Complete the previous workflow step first."))
                messages.warning(request, message)
                return redirect(route)
            return view_func(request, *args, **kwargs)

        return wrapped

    return decorator


def home(request):
    return render(request, "login.html", {"form": LoginForm()})


def about(request):
    return render(request, "about.html")


def contact(request):
    return render(request, "contact.html")


def login_view(request):
    if request.user.is_authenticated:
        return redirect("admin_dashboard" if is_admin(request.user) else "dashboard")
    form = LoginForm(request.POST or None)
    if request.method == "POST":
        if form.is_valid():
            user = authenticate(
                request,
                username=form.cleaned_data["username"],
                password=form.cleaned_data["password"],
            )
            if user:
                profile = ensure_profile(user)
                selected_role = form.cleaned_data["role"]
                role_matches = profile.role == selected_role
                if role_matches and (
                    not user.is_superuser
                    or selected_role == UserProfile.ROLE_ADMIN
                ):
                    login(request, user)
                    if selected_role == UserProfile.ROLE_OFFICER:
                        get_workflow(user)
                    return redirect(
                        "admin_dashboard"
                        if selected_role == UserProfile.ROLE_ADMIN
                        else "dashboard"
                    )
        messages.error(request, "Invalid username, password, or selected role.")
    return render(request, "login.html", {"form": form})

def logout_view(request):
    logout(request)
    return redirect("login")

@login_required
def profile(request):
    ensure_profile(request.user)
    return render(request, "profile.html", {"profile": request.user.profile})

@login_required
def dashboard(request):
    ensure_profile(request.user)
    if is_admin(request.user):
        return redirect("admin_dashboard")
    workflow = get_workflow(request.user)
    datasets = Dataset.objects.filter(uploaded_by=request.user)
    predictions = Prediction.objects.filter(created_by=request.user)
    reports = Report.objects.filter(generated_by=request.user)
    current_stage = min(workflow.completed_stage + 1, 7)
    current_urls = ["upload", "data_preview", "preprocess", "predict", "prediction_results", "visualize", "reports", "history"]
    workflow_labels = [
        "Upload Dataset", "Data Preview", "Data Preprocessing", "Prediction",
        "Prediction Results", "Visualization", "Report", "History",
    ]
    recent_activities = []
    for prediction in predictions.select_related(
        "model", "dataset"
    ).order_by("-created_at")[:10]:
        recent_activities.append({
            "created_at": prediction.created_at,
            "title": f"Forecast generated for {prediction.target_column}",
            "description": prediction.dataset.name,
            "url": reverse("prediction_view", args=[prediction.id]),
            "action": "View result",
        })
    for dataset in datasets.order_by("-uploaded_at")[:10]:
        recent_activities.append({
            "created_at": dataset.uploaded_at,
            "title": "Dataset added",
            "description": f"{dataset.name} · {dataset.row_count:,} records",
            "url": reverse("upload"),
            "action": "Add data",
        })
    for report in reports.order_by("-generated_at")[:10]:
        recent_activities.append({
            "created_at": report.generated_at,
            "title": "Report generated",
            "description": report.title,
            "url": reverse("report_preview", args=[report.id]),
            "action": "View report",
        })
    for event in AuditEvent.objects.filter(actor=request.user).order_by("-created_at")[:20]:
        if event.entity_type in {"Dataset", "Prediction", "Report"}:
            continue
        route_name = (
            "preprocess" if event.entity_type == "ProcessingRun"
            else "visualize" if event.entity_type == "Visualization"
            else "history"
        )
        recent_activities.append({
            "created_at": event.created_at,
            "title": event.action.replace("_", " ").capitalize(),
            "description": event.entity_type,
            "url": reverse(route_name),
            "action": "Continue",
        })
    recent_activities.sort(
        key=lambda activity: activity["created_at"], reverse=True
    )
    context = {
        "datasets": datasets.count(),
        "predictions": predictions.count(),
        "reports": reports.count(),
        "alerts": predictions.filter(status="Alert").count(),
        "recent": predictions.select_related("model", "dataset").order_by("-created_at")[:5],
        "recent_activities": recent_activities[:15],
        "latest_prediction": predictions.select_related("model", "dataset").order_by("-created_at").first(),
        "latest_report": reports.order_by("-generated_at").first(),
        "workflow": workflow,
        "current_stage": current_stage,
        "current_url": current_urls[current_stage],
        "workflow_labels": workflow_labels,
        "workflow_step_label": workflow_labels[current_stage],
        "is_admin": is_admin(request.user),
    }
    return render(request, "dashboard.html", context)

@officer_required
def upload_dataset(request):
    if request.method == "POST":
        form = UploadDatasetForm(request.POST, request.FILES)
        if form.is_valid():
            f = form.cleaned_data["file"]
            obj = None
            try:
                if settings.VERCEL and not settings.USE_OBJECT_STORAGE:
                    raise OSError(
                        "Persistent upload storage is not configured. "
                        "Set up Neon Object Storage for this Vercel deployment."
                    )
                obj = Dataset.objects.create(
                    name=f.name, file=f, uploaded_by=request.user
                )
                df = read_dataset(obj.file)
                if len(df.columns) < 2 or len(df) < 5:
                    raise ValueError("Dataset must contain at least two columns and five rows.")
                validate_dataset_columns(df)
                obj.row_count, obj.column_count = df.shape
                obj.columns = [str(c) for c in df.columns]
                preview = df.head(8).copy()
                preview = preview.astype(object).where(pd.notna(preview), None)
                # Datetimes need conversion for JSON.
                for col in preview.columns:
                    preview[col] = preview[col].map(
                        lambda x: x.isoformat() if hasattr(x, "isoformat") else x
                    )
                obj.preview = preview.to_dict(orient="records")
                obj.validation_status = "PENDING"
                excluded_rows = int(df.attrs.get("source_records_excluded", 0))
                obj.preprocessing_summary = {
                    "source_recovered": bool(df.attrs.get("source_recovered", False)),
                    "source_records_excluded": excluded_rows,
                }
                obj.save()
                workflow = get_workflow(request.user)
                workflow.dataset = obj
                workflow.processing_run = None
                workflow.model = None
                workflow.prediction = None
                workflow.visualization = None
                workflow.report = None
                workflow.selected_target = ""
                workflow.selected_features = []
                workflow.completed_stage = 0
                workflow.visualization_completed = False
                workflow.save()
                record_audit(
                    request.user,
                    "dataset_uploaded",
                    "Dataset",
                    obj.id,
                    {"name": obj.name, "rows": obj.row_count, "columns": obj.column_count},
                )
                if excluded_rows:
                    messages.warning(
                        request,
                        f"Dataset uploaded: {obj.name}. "
                        f"{len(df):,} valid records are ready; "
                        f"{excluded_rows:,} malformed records were excluded. "
                        "The original uploaded file is retained unchanged.",
                    )
                else:
                    messages.success(
                        request,
                        f"Dataset uploaded: {obj.name} "
                        f"({len(df):,} records ready for preprocessing).",
                    )
                return redirect("data_preview")
            except Exception as exc:
                logger.exception("Could not process uploaded dataset")
                if obj and obj.file:
                    obj.file.delete(save=False)
                if obj:
                    obj.delete()
                messages.error(request, f"Could not process dataset: {exc}")
    else:
        form = UploadDatasetForm()
    return render(request, "upload.html", {"form": form})


@login_required
def manual_data_entry(request):
    if not (
        has_role(request.user, UserProfile.ROLE_OFFICER)
        or is_admin(request.user)
    ):
        messages.error(request, "You are not authorized to enter dataset measurements.")
        return redirect("dashboard")

    mapping_file = settings.BASE_DIR / "config" / "column_mapping.json"
    with mapping_file.open(encoding="utf-8") as source:
        mapping = json.load(source)
    process_columns = [
        {"name": name, "label": metadata.get("label", name)}
        for name, metadata in mapping.items()
        if name != "record_time"
    ]
    valid_columns = {column["name"] for column in process_columns}
    submitted_rows = []
    try:
        submitted_count = min(max(int(request.POST.get("row_count", "5")), 5), 2000)
    except (TypeError, ValueError):
        submitted_count = 5
    for row_number in range(submitted_count):
        submitted_row = {
            "record_time": request.POST.get(
                f"row_{row_number}_record_time", ""
            )
        }
        for column in valid_columns:
            submitted_row[column] = request.POST.get(
                f"row_{row_number}_{column}", ""
            )
        submitted_rows.append(submitted_row)

    if request.method == "POST":
        selected_columns = list(dict.fromkeys(request.POST.getlist("columns")))
        try:
            row_count = int(request.POST.get("row_count", "0"))
            if not 5 <= row_count <= 2000:
                raise ValueError("Enter between 5 and 2,000 measurement rows.")
            if len(selected_columns) < 2 or any(
                column not in valid_columns for column in selected_columns
            ):
                raise ValueError("Select at least two valid process measurements.")

            rows = []
            for row_number in range(row_count):
                timestamp_value = request.POST.get(
                    f"row_{row_number}_record_time", ""
                ).strip()
                timestamp = pd.to_datetime(timestamp_value, errors="coerce")
                if pd.isna(timestamp):
                    raise ValueError(
                        f"Enter a valid measurement date and time for row {row_number + 1}."
                    )
                row = {"record_time": timestamp}
                for column in selected_columns:
                    value = request.POST.get(
                        f"row_{row_number}_{column}", ""
                    ).strip()
                    number = finite_number(value)
                    if number is None:
                        raise ValueError(
                            f"Enter a valid numeric value for "
                            f"{column_display_label(column)} in row {row_number + 1}."
                        )
                    row[column] = number
                rows.append(row)

            dataframe = pd.DataFrame(rows)
            validate_dataset_columns(dataframe)
            if settings.VERCEL and not settings.USE_OBJECT_STORAGE:
                raise OSError(
                    "Persistent upload storage is not configured. "
                    "Set up Neon Object Storage for this Vercel deployment."
                )

            file_name = f"manual_measurements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            csv_buffer = io.StringIO(newline="")
            dataframe.to_csv(csv_buffer, index=False, quoting=csv.QUOTE_MINIMAL)
            dataset = Dataset.objects.create(
                name=file_name,
                file=ContentFile(csv_buffer.getvalue().encode("utf-8"), name=file_name),
                uploaded_by=request.user,
                row_count=len(dataframe),
                column_count=len(dataframe.columns),
                columns=list(dataframe.columns),
                validation_status="PENDING",
                preprocessing_summary={"entry_method": "manual"},
                preview=dataframe.head(8).assign(
                    record_time=lambda frame: frame["record_time"].map(
                        lambda value: value.isoformat()
                    )
                ).to_dict(orient="records"),
            )
            workflow = get_workflow(request.user)
            workflow.dataset = dataset
            workflow.processing_run = None
            workflow.model = None
            workflow.prediction = None
            workflow.visualization = None
            workflow.report = None
            workflow.selected_target = ""
            workflow.selected_features = []
            workflow.completed_stage = 0
            workflow.visualization_completed = False
            workflow.save()
            record_audit(
                request.user,
                "dataset_entered_manually",
                "Dataset",
                dataset.id,
                {
                    "name": dataset.name,
                    "rows": dataset.row_count,
                    "columns": dataset.column_count,
                },
            )
            messages.success(
                request,
                f"Saved {dataset.row_count} manually entered records. Continue to data preview.",
            )
            return redirect(
                "admin_datasets" if is_admin(request.user) else "data_preview"
            )
        except (ValueError, TypeError, OSError) as exc:
            messages.error(request, str(exc))

    return render(
        request,
        "manual_data_entry.html",
        {
            "process_columns": process_columns,
            "selected_columns": request.POST.getlist("columns")
            if request.method == "POST"
            else ["co_a", "hcl_a"],
            "submitted_row_count": request.POST.get("row_count", "5"),
            "submitted_rows": submitted_rows,
        },
    )


@officer_required
@stage_required(0)
def data_preview(request):
    workflow = get_workflow(request.user)
    dataset = workflow.dataset
    if not dataset or dataset.uploaded_by_id != request.user.id:
        messages.info(request, "Upload your dataset to continue.")
        return redirect("upload")
    try:
        df = read_dataset(dataset.file)
        try:
            validate_dataset_columns(df)
        except ValueError:
            dataset.validation_status = "FAILED"
            dataset.save(update_fields=["validation_status"])
            messages.error(request, "Dataset validation failed. Expected record_time and at least two configured process tags.")
            return redirect("upload")
        dataset.validation_status = "VALID"
        dataset.save(update_fields=["validation_status"])
        workflow.completed_stage = max(workflow.completed_stage, 1)
        workflow.save(update_fields=["completed_stage", "updated_at"])
        rows = df.head(10).copy()
        rows = rows.astype(object).where(pd.notna(rows), "")
        rows = rows.to_dict(orient="records")
        return render(request, "data_preview.html", {
            "dataset": dataset, "rows": rows, "columns": list(df.columns)
        })
    except Exception as exc:
        messages.error(request, f"Could not preview dataset: {exc}")
        return redirect("upload")

@officer_required
@stage_required(1)
def preprocess(request):
    workflow = get_workflow(request.user)
    dataset = workflow.dataset
    if not dataset or dataset.uploaded_by_id != request.user.id:
        messages.info(request, "Upload a dataset first.")
        return redirect("upload")
    try:
        df = read_dataset(dataset.file)
        before = len(df)
        cleaned = clean_dataset(df)
        missing_before = int(df.isna().sum().sum())
        missing_after = int(cleaned.isna().sum().sum())
        duplicates_removed = before - len(df.drop_duplicates())
        outliers_detected = 0
        for column in cleaned.select_dtypes(include=np.number).columns:
            q1, q3 = cleaned[column].quantile([0.25, 0.75])
            spread = q3 - q1
            outliers_detected += int(((cleaned[column] < q1 - 1.5 * spread) | (cleaned[column] > q3 + 1.5 * spread)).sum())
        summary = {
            "rows": len(cleaned),
            "original_records": before,
            "source_records_excluded": int(
                dataset.preprocessing_summary.get("source_records_excluded", 0)
            ),
            "columns": len(cleaned.columns),
            "missing_values_handled": missing_before - missing_after,
            "duplicates_removed": duplicates_removed,
            "outliers_detected": outliers_detected,
            "selected_features": workflow.selected_features,
            "feature_selection": "Selected at prediction settings stage",
            "encoding": "Categorical columns are one-hot encoded during training",
            "scaling": "Numeric features are standardized for the selected model pipeline",
            "steps": {
                "missing_values": {
                    "status": "✓",
                    "detail": f"Completed · {missing_before - missing_after} values handled",
                },
                "duplicates": {
                    "status": "✓",
                    "detail": f"Completed · {duplicates_removed} removed",
                },
                "outliers": {
                    "status": "✓",
                    "detail": f"Completed · {outliers_detected} detected, not removed",
                },
                "scaling": {
                    "status": "Pending",
                    "detail": "Applied in the selected model pipeline during training",
                },
                "feature_selection": {
                    "status": "Pending",
                    "detail": "Choose input features in Prediction Settings",
                },
                "validation": {
                    "status": "✓",
                    "detail": "Completed · configured source columns validated",
                },
            },
        }
        dataset.preprocessing_summary = summary
        dataset.save(update_fields=["preprocessing_summary"])
        processing_run = workflow.processing_run
        if processing_run is None:
            processing_run = ProcessingRun.objects.create(
                dataset=dataset, created_by=request.user, summary=summary
            )
        else:
            processing_run.summary = summary
            processing_run.save(update_fields=["summary"])
        workflow.processing_run = processing_run
        workflow.completed_stage = max(workflow.completed_stage, 2)
        workflow.save(update_fields=["processing_run", "completed_stage", "updated_at"])
        record_audit(
            request.user,
            "dataset_preprocessed",
            "ProcessingRun",
            processing_run.id,
            {"dataset_id": dataset.id, "status": processing_run.status},
        )
        return render(request, "preprocess.html", {"dataset": dataset, "summary": summary, "workflow": workflow})
    except Exception as exc:
        processing_run = workflow.processing_run
        if processing_run is None:
            processing_run = ProcessingRun.objects.create(
                dataset=dataset,
                created_by=request.user,
                status="FAILED",
                summary={"error": str(exc)},
            )
            workflow.processing_run = processing_run
            workflow.save(update_fields=["processing_run", "updated_at"])
        else:
            processing_run.status = "FAILED"
            processing_run.summary = {"error": str(exc)}
            processing_run.save(update_fields=["status", "summary"])
        messages.error(request, f"Preprocessing failed: {exc}")
        return redirect("upload")

@officer_required
@stage_required(2)
def predict_settings(request):
    workflow = get_workflow(request.user)
    dataset = workflow.dataset
    if not dataset or dataset.uploaded_by_id != request.user.id:
        return redirect("upload")
    df = read_dataset(dataset.file)
    cleaned = clean_dataset(df)
    numeric = cleaned.select_dtypes(include=np.number).columns.tolist()
    # Exclude helper timestamp by default, but allow it if the user wants it.
    if "record_time_unix" in numeric:
        numeric.remove("record_time_unix")
    if request.method == "POST":
        form = PredictionSettingsForm(request.POST, columns=numeric)
        if form.is_valid():
            features = [f for f in form.cleaned_data["feature_columns"] if f != form.cleaned_data["target_column"]]
            if not features:
                form.add_error("feature_columns", "Select at least one feature other than the target.")
                return render(request, "predict.html", {"form": form, "dataset": dataset, "numeric": numeric})
            workflow.algorithm = form.cleaned_data["algorithm"]
            workflow.selected_target = form.cleaned_data["target_column"]
            workflow.selected_features = features
            workflow.model = None
            workflow.prediction = None
            workflow.visualization = None
            workflow.report = None
            workflow.completed_stage = 3
            workflow.visualization_completed = False
            workflow.save()
            return redirect("prediction_results")
    else:
        form = PredictionSettingsForm(columns=numeric, initial={
            "algorithm": "LINEAR_REGRESSION",
            "target_column": numeric[0] if numeric else "",
            "feature_columns": numeric[1:6],
        })
    return render(request, "predict.html", {"form": form, "dataset": dataset, "numeric": numeric, "workflow": workflow})

@officer_required
@stage_required(3)
def prediction_results(request):
    workflow = get_workflow(request.user)
    dataset = workflow.dataset
    if not dataset or dataset.uploaded_by_id != request.user.id or not workflow.selected_target or not workflow.selected_features:
        messages.warning(request, "Select a model and features before running a prediction.")
        return redirect("predict")
    settings_data = {
        "algorithm": workflow.algorithm,
        "target": workflow.selected_target,
        "features": workflow.selected_features,
    }
    if workflow.prediction_id:
        prediction = workflow.prediction
        presentation = build_result_presentation_context(
            prediction.predicted_value,
            prediction.evaluation.get("last_observed_value"),
            prediction.evaluation,
            prediction.target_column,
            workflow.selected_features,
            prediction.prediction_rows,
        )
        context = {
            "dataset": dataset, "model": workflow.model, "prediction": prediction,
            "predicted": prediction.predicted_value, "actual": prediction.actual_value,
            "metrics": prediction.evaluation, "target": prediction.target_column,
            "target_label": column_display_label(prediction.target_column),
            "algorithm": workflow.model.get_algorithm_display(),
            "r2_percent": float(prediction.evaluation.get("R2") or 0) * 100,
            "last_observed": prediction.evaluation.get("last_observed_value"),
            "features": workflow.selected_features,
        }
        context.update(presentation)
        return render(request, "results.html", context)
    df = read_dataset(dataset.file)
    try:
        bundle, metrics, evaluation = train_next_record_regressor(
            df,
            settings_data["target"],
            settings_data["features"],
            settings_data["algorithm"],
        )
        name = (
            f"{settings_data['algorithm']} - {settings_data['target']} "
            "(next record)"
        )
        model = MLModel.objects.create(
            name=name,
            algorithm=settings_data["algorithm"],
            target_column=settings_data["target"],
            feature_columns=bundle["raw_features"],
            metrics=metrics,
            created_by=request.user,
        )
        buf = io.BytesIO()
        import joblib
        joblib.dump(bundle, buf)
        model.model_file.save(f"model_{model.id}.joblib", ContentFile(buf.getvalue()), save=True)

        # Forecast the next record from the latest observed row.
        history_preview = build_target_history_preview(df, settings_data["target"])
        forecast_source = df.drop_duplicates().copy()
        if "record_time" in forecast_source.columns:
            forecast_source["record_time"] = pd.to_datetime(
                forecast_source["record_time"], errors="coerce"
            )
            forecast_source = forecast_source.loc[
                forecast_source["record_time"].notna()
            ].sort_values("record_time", kind="mergesort")
        observed_targets = pd.to_numeric(
            forecast_source[settings_data["target"]], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        valid_targets = observed_targets.dropna()
        if valid_targets.empty or forecast_source.empty:
            raise ValueError("No valid observed target value is available for forecasting.")
        latest = forecast_source.iloc[-1].to_dict()
        last_observed = float(valid_targets.iloc[-1])
        latest[settings_data["target"]] = last_observed
        predicted = predict_next_record(bundle, latest)
        metrics["last_observed_value"] = last_observed
        metrics["history_preview"] = history_preview
        prediction_rows = evaluation.to_dict(orient="records")
        for row in prediction_rows:
            row["difference"] = float(row["actual"] - row["predicted"])
            row["baseline_difference"] = float(
                row["actual"] - row["baseline_predicted"]
            )
        prediction = Prediction.objects.create(
            dataset=dataset, model=model, target_column=settings_data["target"],
            predicted_value=predicted, actual_value=None, created_by=request.user,
            evaluation=metrics,
            prediction_rows=prediction_rows,
            processing_run=workflow.processing_run,
        )
        workflow.model = model
        workflow.prediction = prediction
        workflow.completed_stage = 4
        workflow.save(update_fields=["model", "prediction", "completed_stage", "updated_at"])
        record_audit(
            request.user,
            "prediction_completed",
            "Prediction",
            prediction.id,
            {"dataset_id": dataset.id, "model_id": model.id, "target": prediction.target_column},
        )
        context = {
            "dataset": dataset,
            "model": model,
            "predicted": predicted,
            "actual": None,
            "last_observed": last_observed,
            "target_label": column_display_label(settings_data["target"]),
            "metrics": metrics,
            "target": settings_data["target"],
            "algorithm": dict(MLModel.ALGORITHMS).get(settings_data["algorithm"], settings_data["algorithm"]),
            "prediction": prediction,
            "features": settings_data["features"],
            "r2_percent": float(metrics.get("R2") or 0) * 100,
        }
        context.update(
            build_result_presentation_context(
                predicted,
                last_observed,
                metrics,
                settings_data["target"],
                settings_data["features"],
                prediction_rows,
            )
        )
        return render(request, "results.html", context)
    except Exception as exc:
        messages.error(request, f"Prediction could not be generated: {exc}")
        return redirect("predict")

@officer_required
@stage_required(4)
@visualization_error_safe
def visualize(request):
    workflow = get_workflow(request.user)
    prediction = workflow.prediction
    if not workflow.dataset or not workflow.model or not prediction:
        messages.warning(request, "Complete a prediction before opening its visualizations.")
        return redirect("prediction_results" if workflow.completed_stage >= 3 else "predict")
    evaluation = pd.DataFrame(prediction.prediction_rows)
    chart_urls = []
    parameter_chart_urls = []
    chart_keys = []
    trend_chart_url = None
    target_values = pd.to_numeric(
        evaluation.get("actual", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    if not target_values.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(target_values, bins=30, color="#5b35c9", alpha=0.85)
        ax.set_title(
            f"Observed test-window distribution: {prediction.target_column}"
        )
        ax.set_xlabel(prediction.target_column)
        ax.set_ylabel("Record count")
        fig.tight_layout()
        chart_key = save_chart(fig, prediction.id)
        if chart_key:
            chart_keys.append(chart_key)
            try:
                chart_url = default_storage.url(chart_key)
                chart_urls.append(chart_url)
                parameter_chart_urls.append(chart_url)
            except Exception:
                logger.exception("Could not create visualization chart URL")
    if not evaluation.empty and {"actual", "predicted"}.issubset(evaluation.columns):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(evaluation.index, evaluation["actual"], label="Actual")
        ax.plot(evaluation.index, evaluation["predicted"], label="Predicted")
        ax.set_title(f"{prediction.target_column} - Next-record Actual vs Forecast")
        ax.set_xlabel("Test record")
        ax.set_ylabel(prediction.target_column)
        ax.legend()
        fig.tight_layout()
        chart_key = save_chart(fig, prediction.id)
        if chart_key:
            chart_keys.append(chart_key)
            try:
                trend_chart_url = default_storage.url(chart_key)
                chart_urls.append(trend_chart_url)
            except Exception:
                logger.exception("Could not create visualization chart URL")
    if workflow.algorithm == "RANDOM_FOREST" and workflow.model.model_file:
        bundle = load_joblib_file(workflow.model.model_file)
        fitted_model = bundle["model"]
        if hasattr(fitted_model, "feature_importances_"):
            importance = pd.Series(fitted_model.feature_importances_, index=bundle["features"]).sort_values().tail(15)
            fig, ax = plt.subplots(figsize=(9, 4))
            importance.plot.barh(ax=ax)
            ax.set_title("Random Forest Feature Importance")
            ax.set_xlabel("Importance")
            fig.tight_layout()
            chart_key = save_chart(fig, prediction.id)
            if chart_key:
                chart_keys.append(chart_key)
                try:
                    chart_url = default_storage.url(chart_key)
                    chart_urls.append(chart_url)
                    parameter_chart_urls.append(chart_url)
                except Exception:
                    logger.exception("Could not create visualization chart URL")
    active_view = request.GET.get("view", "parameter")
    if active_view not in {"parameter", "emissions", "oxygen", "fuel", "trends"}:
        active_view = "parameter"
    emission_chart_url = None
    emission_tags = []
    if active_view == "emissions":
        source = read_dataset(workflow.dataset.file)
        emission_tags = [
            tag
            for tag in EMISSION_TAGS
            if tag in source.columns
            and pd.to_numeric(source[tag], errors="coerce").notna().any()
        ]
        if emission_tags:
            sample = source.tail(2000)
            timestamps = (
                pd.to_datetime(sample["record_time"], errors="coerce")
                if "record_time" in sample.columns
                else pd.Series(sample.index, index=sample.index)
            )
            fig, axes = plt.subplots(
                len(emission_tags),
                1,
                figsize=(10, max(3, 2.5 * len(emission_tags))),
                sharex=True,
                squeeze=False,
            )
            for ax, tag in zip(axes[:, 0], emission_tags):
                values = pd.to_numeric(sample[tag], errors="coerce")
                ax.plot(timestamps, values, linewidth=0.8)
                ax.set_title(f"{column_display_label(tag)} ({tag})")
                ax.set_ylabel("Source value")
                ax.grid(alpha=0.2)
            axes[-1, 0].set_xlabel("Record time" if "record_time" in sample.columns else "Record index")
            fig.suptitle("Historical emission-tag values (latest 2,000 records)")
            fig.tight_layout()
            chart_key = save_chart(fig, prediction.id)
            if chart_key:
                chart_keys.append(chart_key)
                try:
                    emission_chart_url = default_storage.url(chart_key)
                except Exception:
                    logger.exception("Could not create emission chart URL")
    visualization, _ = Visualization.objects.update_or_create(
        prediction=prediction,
        defaults={
            "dataset": workflow.dataset,
            "model": workflow.model,
            "created_by": request.user,
            "chart_files": chart_keys,
        },
    )
    workflow.visualization = visualization
    workflow.visualization_completed = bool(chart_urls)
    if workflow.visualization_completed:
        workflow.completed_stage = max(workflow.completed_stage, 5)
        workflow.save(update_fields=["visualization", "visualization_completed", "completed_stage", "updated_at"])
        record_audit(
            request.user,
            "visualization_generated",
            "Visualization",
            visualization.id,
            {"prediction_id": prediction.id, "charts": len(chart_urls)},
        )
    return render(request, "visualize.html", {
        "dataset": workflow.dataset,
        "model": workflow.model,
        "prediction": prediction,
        "chart_urls": chart_urls,
        "parameter_chart_urls": parameter_chart_urls,
        "trend_chart_url": trend_chart_url,
        "active_view": active_view,
        "emission_chart_url": emission_chart_url,
        "emission_tags": emission_tags,
        "target": prediction.target_column,
        "target_label": column_display_label(prediction.target_column),
    })

@officer_required
@stage_required(5)
def reports(request):
    return render(request, "reports.html", {
        "workflow": get_workflow(request.user),
        "reports": Report.objects.filter(generated_by=request.user).order_by("-generated_at")[:10],
    })

@officer_required
@stage_required(5)
def generate_report(request):
    if request.method != "POST":
        return redirect("reports")
    workflow = get_workflow(request.user)
    dataset, model, prediction = workflow.dataset, workflow.model, workflow.prediction
    if not dataset or not model or not prediction or not workflow.visualization_completed:
        messages.error(request, "Complete the prediction and visualization before generating a report.")
        return redirect("visualize")
    title = request.POST.get("title") or f"Incineration Prediction Report - {datetime.now():%B %Y}"
    report = Report.objects.create(
        title=title,
        report_type=request.POST.get("report_type", "SUMMARY"),
        dataset=dataset,
        model=model,
        prediction=prediction,
        visualization=workflow.visualization,
        generated_by=request.user,
        content={
            "sections": ["dataset", "preprocessing", "model", "target", "features", "evaluation", "prediction", "visualizations", "system"],
            "dataset": dataset.name,
            "rows": dataset.row_count,
            "columns": dataset.column_count,
            "preprocessing": dataset.preprocessing_summary,
            "algorithm": model.get_algorithm_display(),
            "features": model.feature_columns,
            "target": model.target_column if model else None,
            "prediction_mode": prediction.evaluation.get(
                "prediction_mode", "same_record"
            ),
            "metrics": prediction.evaluation,
            "predicted": prediction.predicted_value,
            "actual": prediction.actual_value,
            "last_observed": prediction.evaluation.get("last_observed_value"),
            "prediction_mode": prediction.evaluation.get(
                "prediction_mode", "same_record"
            ),
            "forecast_horizon_records": prediction.evaluation.get(
                "forecast_horizon_records"
            ),
            "prediction_rows": prediction.prediction_rows,
            "visualizations": workflow.visualization.chart_files,
            "system": "NEMA Incineration ML Decision Support System",
        },
    )
    workflow.report = report
    workflow.completed_stage = max(workflow.completed_stage, 6)
    workflow.save(update_fields=["report", "completed_stage", "updated_at"])
    record_audit(
        request.user,
        "report_generated",
        "Report",
        report.id,
        {"prediction_id": prediction.id, "dataset_id": dataset.id},
    )
    return redirect("report_preview", report_id=report.id)

@officer_required
def report_preview(request, report_id):
    report = get_object_or_404(Report, pk=report_id, generated_by=request.user)
    return render(request, "report_preview.html", {"report": report})

@officer_required
def download_pdf(request, report_id):
    report = get_object_or_404(Report, pk=report_id, generated_by=request.user)
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import mm
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    _, height = A4
    y = height - 25*mm
    c.setFont("Helvetica-Bold", 16)
    c.drawString(20*mm, y, "NEMA Incineration Prediction Report")
    y -= 10*mm
    c.setFont("Helvetica", 10)
    lines = [
        f"Title: {report.title}",
        f"Dataset: {report.content.get('dataset', '-')}",
        f"Records: {report.content.get('rows', '-')}",
        f"Columns: {report.content.get('columns', '-')}",
        f"Model: {report.content.get('algorithm', '-')}",
        f"Target: {report.content.get('target', '-')}",
        f"Input features: {', '.join(report.content.get('features', []))}",
        f"Forecast horizon: next {report.content.get('forecast_horizon_records', 1)} record(s)",
        f"Original records: {report.content.get('preprocessing', {}).get('original_records', '-')}",
        f"Duplicates removed: {report.content.get('preprocessing', {}).get('duplicates_removed', '-')}",
        f"Missing values handled: {report.content.get('preprocessing', {}).get('missing_values_handled', '-')}",
        f"Outliers detected: {report.content.get('preprocessing', {}).get('outliers_detected', '-')}",
        f"Final records: {report.content.get('preprocessing', {}).get('rows', '-')}",
        "Model metrics:",
    ]
    if report.content.get("prediction_mode") == "next_record":
        lines.insert(
            -1,
            f"Forecast horizon: next {report.content.get('forecast_horizon_records', 1)} record(s)",
        )
        lines.insert(
            -1,
            f"Latest observed target value: {report.content.get('last_observed', '-')}",
        )
        lines.insert(-1, f"Next-record forecast: {report.content.get('predicted', '-')}")
    else:
        lines.insert(-1, f"Actual value: {report.content.get('actual', '-')}")
        lines.insert(-1, f"Predicted value: {report.content.get('predicted', '-')}")
    for line in lines:
        if y < 25*mm:
            c.showPage()
            y = height - 25*mm
            c.setFont("Helvetica", 10)
        c.drawString(20*mm, y, line[:110])
        y -= 6*mm
    for k, v in report.content.get("metrics", {}).items():
        if y < 25*mm:
            c.showPage()
            y = height - 25*mm
            c.setFont("Helvetica", 10)
        c.drawString(30*mm, y, f"{k}: {v}")
        y -= 5*mm
    y -= 5*mm
    c.setFont("Helvetica-Bold", 11)
    c.drawString(20*mm, y, "Prediction Evaluation (first 25 test records)")
    y -= 7*mm
    c.setFont("Helvetica", 8)
    for row in report.content.get("prediction_rows", [])[:25]:
        if y < 20*mm:
            c.showPage()
            y = height - 20*mm
        c.drawString(20*mm, y, f"Actual: {row.get('actual')}  Predicted: {row.get('predicted')}  Difference: {row.get('difference')}")
        y -= 4*mm
    for image_name in report.content.get("visualizations", []):
        if default_storage.exists(image_name):
            c.showPage()
            c.setFont("Helvetica-Bold", 12)
            c.drawString(20*mm, height - 20*mm, image_name.rsplit("/", 1)[-1])
            from reportlab.lib.utils import ImageReader
            with default_storage.open(image_name, "rb") as image_file:
                image_data = io.BytesIO(image_file.read())
            c.drawImage(ImageReader(image_data), 20*mm, 35*mm, width=170*mm, height=115*mm, preserveAspectRatio=True, anchor="c")
    y -= 5*mm
    c.setFont("Helvetica", 9)
    c.drawString(20*mm, 15*mm, "Advisory decision support only. This system does not control incineration equipment.")
    c.save()
    buf.seek(0)
    return FileResponse(buf, as_attachment=True, filename=f"report_{report.id}.pdf")

@officer_required
def download_excel(request, report_id):
    report = get_object_or_404(Report, pk=report_id, generated_by=request.user)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        content = report.content
        overview = {
            "Report": report.title,
            "Generated by": request.user.username,
            "Dataset": content.get("dataset"),
            "Records": content.get("rows"),
            "Columns": content.get("columns"),
            "Model": content.get("algorithm"),
            "Target": content.get("target"),
            "Features": ", ".join(content.get("features", [])),
            "Prediction mode": content.get("prediction_mode", "same_record"),
            "System": content.get("system"),
        }
        if content.get("prediction_mode") == "next_record":
            overview["Latest observed target"] = content.get("last_observed")
            overview["Next-record forecast"] = content.get("predicted")
            overview["Forecast horizon (records)"] = content.get(
                "forecast_horizon_records"
            )
        else:
            overview["Actual"] = content.get("actual")
            overview["Predicted"] = content.get("predicted")
        pd.DataFrame([overview]).to_excel(writer, index=False, sheet_name="Dataset Summary")
        pd.DataFrame([content.get("preprocessing", {})]).to_excel(
            writer, index=False, sheet_name="Preprocessing"
        )
        pd.DataFrame(
            list(content.get("metrics", {}).items()), columns=["Metric", "Value"]
        ).to_excel(writer, index=False, sheet_name="Model Evaluation")
        pd.DataFrame(content.get("prediction_rows", [])).to_excel(
            writer, index=False, sheet_name="Prediction Results"
        )
        pd.DataFrame(
            {"Visualization file": content.get("visualizations", [])}
        ).to_excel(writer, index=False, sheet_name="Visualizations")
    output.seek(0)
    return FileResponse(output, as_attachment=True, filename=f"report_{report.id}.xlsx")


@officer_required
def download_page(request, report_id):
    report = get_object_or_404(Report, pk=report_id, generated_by=request.user)
    return render(request, "download.html", {"report": report})

@officer_required
@stage_required(6)
def history(request):
    predictions = list(
        Prediction.objects.filter(created_by=request.user)
        .select_related("model", "dataset")
        .order_by("-created_at")
    )
    reports_by_prediction = {}
    prediction_ids = [prediction.id for prediction in predictions]
    reports = Report.objects.filter(
        prediction_id__in=prediction_ids,
        generated_by=request.user,
    ).order_by("-generated_at")
    for report in reports:
        reports_by_prediction.setdefault(report.prediction_id, report)
    rows = [{
        "prediction": prediction,
        "report": reports_by_prediction.get(prediction.id),
        "r2_percent": float(prediction.evaluation.get("R2") or 0) * 100,
        "prediction_mode": prediction.evaluation.get(
            "prediction_mode", "same_record"
        ),
    } for prediction in predictions]
    return render(request, "history.html", {"rows": rows})


@officer_required
def prediction_view(request, prediction_id):
    prediction = get_object_or_404(
        Prediction.objects.select_related("model", "dataset"),
        pk=prediction_id,
        created_by=request.user,
    )
    latest_observed = prediction.evaluation.get("last_observed_value")
    if latest_observed is None:
        latest_observed = prediction.actual_value
    features = [
        feature
        for feature in (
            prediction.model.feature_columns if prediction.model else []
        )
        if feature != f"{prediction.target_column}__previous_record"
    ]
    presentation = build_result_presentation_context(
        prediction.predicted_value,
        latest_observed,
        prediction.evaluation,
        prediction.target_column,
        features,
        prediction.prediction_rows,
    )
    context = {
        "dataset": prediction.dataset,
        "model": prediction.model,
        "prediction": prediction,
        "predicted": prediction.predicted_value,
        "actual": prediction.actual_value,
        "metrics": prediction.evaluation,
        "target": prediction.target_column,
        "target_label": column_display_label(prediction.target_column),
        "algorithm": prediction.model.get_algorithm_display() if prediction.model else "—",
        "r2_percent": float(prediction.evaluation.get("R2") or 0) * 100,
        "last_observed": latest_observed,
        "features": features,
    }
    context.update(presentation)
    return render(request, "results.html", context)

@admin_required
def admin_dashboard(request):
    storage_bytes = 0
    for stored_file in list(Dataset.objects.only("file")) + list(MLModel.objects.only("model_file")):
        file_field = getattr(stored_file, "file", None) or getattr(stored_file, "model_file", None)
        try:
            storage_bytes += file_field.size if file_field else 0
        except (OSError, ValueError):
            continue
    activities = []
    for prediction in Prediction.objects.select_related(
        "created_by", "dataset"
    ).order_by("-created_at")[:30]:
        activities.append({
            "created_at": prediction.created_at,
            "title": f"Forecast generated for {prediction.target_column}",
            "description": (
                f"{prediction.created_by.username if prediction.created_by else 'Unknown user'} · "
                f"{prediction.dataset.name}"
            ),
            "url": reverse("user_activity"),
            "action": "View predictions",
        })
    for dataset in Dataset.objects.select_related("uploaded_by").order_by("-uploaded_at")[:30]:
        activities.append({
            "created_at": dataset.uploaded_at,
            "title": "Dataset added",
            "description": (
                f"{dataset.name} · {dataset.row_count:,} records · "
                f"{dataset.uploaded_by.username if dataset.uploaded_by else 'Unknown user'}"
            ),
            "url": reverse("admin_datasets"),
            "action": "View datasets",
        })
    for model in MLModel.objects.order_by("-created_at")[:30]:
        activities.append({
            "created_at": model.created_at,
            "title": "Model trained",
            "description": f"{model.name} · {model.get_algorithm_display()}",
            "url": reverse("models"),
            "action": "View models",
        })
    for report in Report.objects.select_related("generated_by").order_by("-generated_at")[:30]:
        activities.append({
            "created_at": report.generated_at,
            "title": "Report generated",
            "description": (
                f"{report.title} · "
                f"{report.generated_by.username if report.generated_by else 'Unknown user'}"
            ),
            "url": reverse("admin_reports"),
            "action": "View reports",
        })
    for event in AuditEvent.objects.select_related("actor").order_by("-created_at")[:30]:
        if event.entity_type in {"Dataset", "Prediction", "Report"}:
            continue
        activities.append({
            "created_at": event.created_at,
            "title": event.action.replace("_", " ").capitalize(),
            "description": (
                f"{event.actor.username if event.actor else 'System'} · "
                f"{event.entity_type}"
                + (f" #{event.entity_id}" if event.entity_id else "")
            ),
            "url": reverse("audit_log"),
            "action": "View audit log",
        })
    activities.sort(key=lambda activity: activity["created_at"], reverse=True)

    context = {
        "users": User.objects.count(),
        "officers": UserProfile.objects.filter(role=UserProfile.ROLE_OFFICER).count(),
        "datasets": Dataset.objects.count(),
        "models": MLModel.objects.count(),
        "reports": Report.objects.count(),
        "active_users": User.objects.filter(is_active=True).count(),
        "last_model": MLModel.objects.order_by("-created_at").first(),
        "recent_activities": activities[:20],
        "storage_used_mb": round(storage_bytes / (1024 * 1024), 2),
    }
    return render(request, "admin_dashboard.html", context)

@admin_required
def user_management(request):
    if request.method == "POST":
        form = UserCreateForm(request.POST)
        if form.is_valid():
            full_name = form.cleaned_data["full_name"].strip().split(maxsplit=1)
            u = User.objects.create_user(
                username=form.cleaned_data["username"],
                email=form.cleaned_data["email"],
                password=form.cleaned_data["password"],
                first_name=full_name[0],
                last_name=full_name[1] if len(full_name) > 1 else "",
                is_active=form.cleaned_data["is_active"] != "False",
            )
            UserProfile.objects.create(
                user=u,
                role=UserProfile.ROLE_OFFICER,
                department=form.cleaned_data["department"],
            )
            record_audit(request.user, "officer_created", "User", u.id, {"username": u.username})
            messages.success(
                request,
                f"Officer account {u.username} created as "
                f"{'active' if u.is_active else 'inactive'}. "
                "They can sign in using the Environmental Officer role.",
            )
            return redirect("users")
    else:
        form = UserCreateForm()
    officers = User.objects.filter(profile__role=UserProfile.ROLE_OFFICER).select_related("profile").order_by("username")
    return render(request, "users.html", {"form": form, "users": officers})

@admin_required
def model_management(request):
    return render(request, "models.html", {"models": MLModel.objects.order_by("-created_at")})


@admin_required
def admin_datasets(request):
    datasets = Dataset.objects.select_related("uploaded_by").order_by("-uploaded_at")
    rows = [{
        "dataset": dataset,
        "processing_status": "Completed" if dataset.processing_runs.filter(status="COMPLETED").exists() else "Pending",
        "prediction_status": "Completed" if dataset.prediction_set.exists() else "Pending",
    } for dataset in datasets]
    return render(request, "admin_datasets.html", {"datasets": rows})


@admin_required
def admin_reports(request):
    return render(request, "admin_reports.html", {
        "reports": Report.objects.select_related("generated_by", "dataset", "model").order_by("-generated_at")[:100]
    })


@admin_required
def user_activity(request):
    recent_predictions = Prediction.objects.select_related("created_by", "dataset", "model").order_by("-created_at")[:100]
    recent_uploads = Dataset.objects.select_related("uploaded_by").order_by("-uploaded_at")[:100]
    return render(request, "user_activity.html", {
        "predictions": recent_predictions,
        "uploads": recent_uploads,
    })


@admin_required
def audit_log(request):
    events = AuditEvent.objects.select_related("actor").order_by("-created_at")[:200]
    return render(request, "audit_log.html", {"events": events})


@admin_required
def system_settings(request):
    return render(request, "system_settings.html", {
        "database_engine": settings.DATABASES["default"]["ENGINE"].rsplit(".", 1)[-1],
        "timezone": settings.TIME_ZONE,
        "debug_enabled": settings.DEBUG,
        "upload_limit_mb": MAX_UPLOAD_SIZE // (1024 * 1024),
    })


@admin_required
def officer_edit(request, user_id):
    officer = get_object_or_404(User, pk=user_id, profile__role=UserProfile.ROLE_OFFICER)
    if request.method == "POST":
        form = OfficerUpdateForm(request.POST)
        if form.is_valid():
            name_parts = form.cleaned_data["full_name"].strip().split(maxsplit=1)
            officer.first_name = name_parts[0]
            officer.last_name = name_parts[1] if len(name_parts) > 1 else ""
            officer.email = form.cleaned_data["email"]
            officer.save(update_fields=["first_name", "last_name", "email"])
            officer.profile.department = form.cleaned_data["department"]
            officer.profile.save(update_fields=["department"])
            record_audit(request.user, "officer_updated", "User", officer.id)
            messages.success(request, f"Officer {officer.username} updated.")
            return redirect("users")
    else:
        form = OfficerUpdateForm(initial={
            "full_name": officer.get_full_name(),
            "email": officer.email,
            "department": officer.profile.department,
        })
    return render(request, "officer_edit.html", {"form": form, "officer": officer})


@admin_required
def officer_status(request, user_id):
    if request.method != "POST":
        return redirect("users")
    officer = get_object_or_404(User, pk=user_id, profile__role=UserProfile.ROLE_OFFICER)
    officer.is_active = not officer.is_active
    officer.save(update_fields=["is_active"])
    record_audit(request.user, "officer_status_changed", "User", officer.id, {"active": officer.is_active})
    messages.success(request, f"Officer {officer.username} status updated.")
    return redirect("users")


@admin_required
def officer_reset_password(request, user_id):
    officer = get_object_or_404(User, pk=user_id, profile__role=UserProfile.ROLE_OFFICER)
    if request.method == "POST":
        password = request.POST.get("password", "")
        confirmation = request.POST.get("confirm_password", "")
        if len(password) < 8 or password != confirmation:
            messages.error(request, "Use matching passwords of at least 8 characters.")
        else:
            officer.set_password(password)
            officer.save(update_fields=["password"])
            record_audit(request.user, "officer_password_reset", "User", officer.id)
            messages.success(request, f"Password reset for {officer.username}.")
    return redirect("users")


@admin_required
def model_status(request, model_id):
    if request.method == "POST":
        model = get_object_or_404(MLModel, pk=model_id)
        model.active = not model.active
        model.save(update_fields=["active"])
        record_audit(request.user, "model_status_changed", "MLModel", model.id, {"active": model.active})
        messages.success(request, f"Model {model.name} status updated.")
    return redirect("models")
