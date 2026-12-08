import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.base import File
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
import pandas as pd

from nema_dss.settings import get_allowed_hosts
from nema_dss.settings import get_csrf_trusted_origins

from .forms import MAX_UPLOAD_SIZE, UploadDatasetForm
from .ml import (
    predict_next_record,
    read_dataset,
    train_next_record_regressor,
    train_regressor,
)
from .models import AuditEvent, Dataset, Prediction, UserProfile, Workflow
from .views import (
    build_metric_comparison,
    build_prediction_advice,
    build_result_presentation_context,
)


class NonSeekableStream(io.BytesIO):
    def seekable(self):
        return False

    def seek(self, *args, **kwargs):
        raise io.UnsupportedOperation("stream is not seekable")


class VercelAllowedHostsTests(SimpleTestCase):
    def test_project_vercel_domain_is_allowed_by_default(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIn("nema-system.vercel.app", get_allowed_hosts())

    def test_vercel_deployment_hosts_are_allowed(self):
        with patch.dict(
            "os.environ",
            {
                "ALLOWED_HOSTS": "localhost",
                "VERCEL_URL": "nema-system-preview.vercel.app",
                "VERCEL_PROJECT_PRODUCTION_URL": "nema-system.vercel.app",
                "VERCEL_BRANCH_URL": "nema-system-git-main.vercel.app",
            },
        ):
            self.assertEqual(
                get_allowed_hosts(),
                [
                    "localhost",
                    "nema-system-preview.vercel.app",
                    "nema-system.vercel.app",
                    "nema-system-git-main.vercel.app",
                ],
            )

    def test_explicit_csrf_origins_are_combined_with_allowed_app_origins(self):
        with patch.dict(
            "os.environ",
            {"CSRF_TRUSTED_ORIGINS": "https://custom.example.test"},
            clear=True,
        ):
            origins = get_csrf_trusted_origins()

        self.assertIn("https://custom.example.test", origins)
        self.assertIn("https://nema-system.vercel.app", origins)
        self.assertNotIn("https://localhost", origins)

    def test_csrf_origin_uses_scheme_and_port_from_explicit_local_origin(self):
        with patch.dict(
            "os.environ",
            {"CSRF_TRUSTED_ORIGINS": "http://192.168.1.8:8000"},
            clear=True,
        ):
            origins = get_csrf_trusted_origins()

        self.assertIn("http://192.168.1.8:8000", origins)


class PredictionAdviceTests(SimpleTestCase):
    def test_advice_explains_target_forecast_and_selected_process_conditions(self):
        advice = build_prediction_advice(
            12.0,
            10.0,
            {
                "MAE": 1.0,
                "RMSE": 1.2,
                "R2": 0.7,
                "persistence_baseline_MAE": 1.5,
                "persistence_baseline_RMSE": 1.7,
                "persistence_baseline_R2": 0.3,
            },
            "co_a",
            ["hcl_a", "f051_sp_int"],
        )

        self.assertIn("Carbon monoxide concentration may increase", advice["summary"])
        self.assertIn("may increase at the next available record", advice["summary"])
        self.assertIn("closer monitoring may be necessary", advice["monitoring"])
        self.assertIn("Hydrogen chloride concentration", advice["process_review"])
        self.assertIn("Grate speed / F051 setting", advice["process_review"])
        self.assertNotIn("baseline", str(advice).lower())
        self.assertNotIn("r²", str(advice).lower())

    def test_advice_does_not_explain_model_metrics_or_baseline(self):
        advice = build_prediction_advice(
            7.5,
            10.0,
            {
                "MAE": 2.0,
                "RMSE": 2.2,
                "R2": 0.2,
                "persistence_baseline_MAE": 1.0,
                "persistence_baseline_RMSE": 1.2,
                "persistence_baseline_R2": 0.1,
            },
        )

        self.assertIn("may decrease", advice["summary"])
        self.assertEqual(advice["status"], "MONITOR")
        self.assertIn("closer monitoring may be necessary", advice["monitoring"])
        self.assertNotIn("reliability", advice)
        self.assertNotIn("limitation", advice)

    def test_advice_marks_unchanged_forecast_as_information(self):
        advice = build_prediction_advice(
            10.0,
            10.0,
            {
                "MAE": 1.0,
                "RMSE": 1.1,
                "R2": 0.5,
                "persistence_baseline_MAE": 1.2,
                "persistence_baseline_RMSE": 1.4,
                "persistence_baseline_R2": 0.3,
            },
            "co_a",
        )

        self.assertIn("remain close to the latest observed value", advice["summary"])
        self.assertEqual(advice["status"], "INFORMATION")
        self.assertIn("Continue routine monitoring", advice["monitoring"])

    def test_negative_r2_does_not_add_model_weakness_to_advice(self):
        advice = build_prediction_advice(
            1.0003,
            1.0,
            {
                "MAE": 0.0002,
                "RMSE": 0.0004,
                "R2": -0.151,
                "persistence_baseline_MAE": 0.0003,
                "persistence_baseline_RMSE": 0.0005,
                "persistence_baseline_R2": -0.6131,
            },
        )

        self.assertEqual(advice["status"], "MONITOR")
        self.assertNotIn("negative", str(advice).lower())
        self.assertNotIn("r²", str(advice).lower())

    def test_missing_baseline_metrics_do_not_affect_officer_advice(self):
        advice = build_prediction_advice(
            2.0,
            1.0,
            {"MAE": 0.2, "RMSE": 0.3, "R2": 0.5},
        )

        self.assertEqual(advice["status"], "MONITOR")
        self.assertNotIn("baseline", str(advice).lower())

    def test_configured_limit_breach_requires_verification_without_metrics(self):
        advice = build_prediction_advice(
            2.0,
            1.0,
            {},
            limits={"upper": 1.5},
        )

        self.assertEqual(advice["status"], "CAUTION - VERIFY")
        self.assertNotIn("baseline", str(advice).lower())

    def test_model_and_baseline_tradeoffs_are_reported_as_mixed(self):
        comparison = build_metric_comparison(
            {
                "MAE": 2.0,
                "RMSE": 1.0,
                "R2": 0.6,
                "persistence_baseline_MAE": 1.0,
                "persistence_baseline_RMSE": 2.0,
                "persistence_baseline_R2": 0.4,
            }
        )

        self.assertIn("Results are mixed", comparison["summary"])
        self.assertEqual(comparison["rows"][0]["comparison"], "Baseline lower (preferred)")
        self.assertEqual(comparison["rows"][2]["comparison"], "Model higher (preferred)")

    def test_percent_change_is_not_shown_for_a_zero_latest_value(self):
        with patch(
            "core.forms._column_mapping",
            return_value={"co_a": {"percentage_change_supported": True}},
        ):
            presentation = build_result_presentation_context(
                1.0,
                0.0,
                {
                    "MAE": 0.2,
                    "RMSE": 0.3,
                    "R2": 0.5,
                    "persistence_baseline_MAE": 0.3,
                    "persistence_baseline_RMSE": 0.4,
                    "persistence_baseline_R2": 0.2,
                },
                "co_a",
                [],
                [],
            )

        self.assertIsNone(presentation["percentage_change"])
        self.assertIn("latest value is zero", presentation["percentage_change_note"])

    def test_percent_change_requires_ratio_scale_metadata(self):
        presentation = build_result_presentation_context(
            12.0,
            10.0,
            {
                "MAE": 0.2,
                "RMSE": 0.3,
                "R2": 0.5,
                "persistence_baseline_MAE": 0.3,
                "persistence_baseline_RMSE": 0.4,
                "persistence_baseline_R2": 0.2,
            },
            "co_a",
            [],
            [],
        )

        self.assertIsNone(presentation["percentage_change"])
        self.assertIn("ratio scale is unverified", presentation["percentage_change_note"])

    def test_percent_change_is_calculated_for_verified_ratio_scale(self):
        with patch(
            "core.forms._column_mapping",
            return_value={"co_a": {"percentage_change_supported": True}},
        ):
            presentation = build_result_presentation_context(
                12.0,
                10.0,
                {
                    "MAE": 0.2,
                    "RMSE": 0.3,
                    "R2": 0.5,
                    "persistence_baseline_MAE": 0.3,
                    "persistence_baseline_RMSE": 0.4,
                    "persistence_baseline_R2": 0.2,
                },
                "co_a",
                [],
                [],
            )

        self.assertEqual(presentation["percentage_change"], 20.0)


class DemoDatasetTests(SimpleTestCase):
    def test_loads_joblib_file_from_non_seekable_storage_stream(self):
        import io
        import joblib
        from django.core.files.base import File
        from .views import load_joblib_file

        class NonSeekableModelStream(io.BytesIO):
            def seekable(self):
                return False

            def seek(self, *args, **kwargs):
                raise io.UnsupportedOperation("stream is not seekable")

        stored = io.BytesIO()
        joblib.dump({"model": "loaded"}, stored)

        class NonSeekableModelFile:
            def open(self, mode):
                return File(
                    NonSeekableModelStream(stored.getvalue()),
                    name="model.joblib",
                )

        bundle = load_joblib_file(NonSeekableModelFile())

        self.assertEqual(bundle, {"model": "loaded"})

    def test_reads_csv_from_non_seekable_storage_stream(self):
        content = (
            b"record_time,co_a,hcl_a\n"
            b"2024-01-01 00:00:00,1,2\n"
            b"2024-01-01 00:05:00,2,3\n"
            b"2024-01-01 00:10:00,3,4\n"
            b"2024-01-01 00:15:00,4,5\n"
            b"2024-01-01 00:20:00,5,6\n"
        )
        source = File(NonSeekableStream(content), name="dataset.csv")

        dataframe = read_dataset(source)

        self.assertEqual(len(dataframe), 5)
        self.assertEqual(list(dataframe.columns), ["record_time", "co_a", "hcl_a"])

    def test_reads_excel_from_non_seekable_storage_stream(self):
        workbook = io.BytesIO()
        pd.DataFrame(
            {
                "record_time": ["2024-01-01 00:00:00"],
                "co_a": [1.0],
                "hcl_a": [2.0],
            }
        ).to_excel(workbook, index=False)
        source = File(
            NonSeekableStream(workbook.getvalue()), name="dataset.xlsx"
        )

        dataframe = read_dataset(source)

        self.assertEqual(len(dataframe), 1)
        self.assertEqual(list(dataframe.columns), ["record_time", "co_a", "hcl_a"])

    def test_synthetic_dataset_can_train_a_model(self):
        dataset_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "demo_test_dataset.csv"
        )
        dataframe = read_dataset(dataset_path)

        self.assertGreaterEqual(len(dataframe), 100)
        self.assertIn("record_time", dataframe.columns)
        self.assertIn("co_a", dataframe.columns)
        self.assertIn("aicsa_071", dataframe.columns)
        self.assertIn("f051_sp_int", dataframe.columns)
        self.assertIn("f052_sp_int", dataframe.columns)

        _, metrics, evaluation = train_regressor(
            dataframe,
            "co_a",
            ["aicsa_071", "f051_sp_int", "f052_sp_int"],
            "RANDOM_FOREST",
        )

        self.assertEqual(
            metrics["training_rows"] + metrics["testing_rows"], len(dataframe)
        )
        self.assertEqual(len(evaluation), metrics["testing_rows"])
        self.assertGreaterEqual(metrics["R2"], 0.0)

    def test_next_record_forecast_uses_lagged_target_and_chronological_holdout(self):
        dataframe = pd.DataFrame({
            "record_time": pd.date_range("2024-01-01", periods=30, freq="s"),
            "co_a": list(range(30)),
            "hcl_a": [value * 2 for value in range(30)],
        })

        bundle, metrics, evaluation = train_next_record_regressor(
            dataframe,
            "co_a",
            ["hcl_a"],
            "LINEAR_REGRESSION",
        )

        self.assertEqual(metrics["forecast_horizon_records"], 1)
        self.assertEqual(metrics["validation_strategy"], "chronological_80_20")
        self.assertEqual(metrics["training_rows"], 23)
        self.assertEqual(metrics["testing_rows"], 6)
        self.assertEqual(evaluation.iloc[0]["actual"], 24)
        self.assertAlmostEqual(
            predict_next_record(bundle, dataframe.iloc[-1].to_dict()),
            30.0,
            places=5,
        )
        self.assertEqual(
            evaluation["baseline_predicted"].tolist(),
            dataframe["co_a"].iloc[23:-1].tolist(),
        )
        actual = evaluation["actual"].tolist()
        predictions = evaluation["predicted"].tolist()
        absolute_errors = [
            abs(actual_value - predicted_value)
            for actual_value, predicted_value in zip(actual, predictions)
        ]
        squared_errors = [
            (actual_value - predicted_value) ** 2
            for actual_value, predicted_value in zip(actual, predictions)
        ]
        self.assertAlmostEqual(
            metrics["MAE"], sum(absolute_errors) / len(actual)
        )
        self.assertAlmostEqual(
            metrics["RMSE"], (sum(squared_errors) / len(actual)) ** 0.5
        )

    def test_next_record_validation_imputation_is_fitted_on_training_rows_only(self):
        feature_values = [1.0] * 24 + [1000.0] * 6
        feature_values[24] = float("nan")
        dataframe = pd.DataFrame({
            "record_time": pd.date_range("2024-01-01", periods=30, freq="s"),
            "co_a": [100.0 + index for index in range(30)],
            "hcl_a": feature_values,
        })

        _, metrics, evaluation = train_next_record_regressor(
            dataframe,
            "co_a",
            ["hcl_a"],
            "LINEAR_REGRESSION",
        )

        self.assertEqual(metrics["training_rows"], 23)
        self.assertEqual(
            evaluation.attrs["training_imputation_values"]["hcl_a"],
            1.0,
        )
        self.assertEqual(
            evaluation["actual"].tolist(),
            dataframe["co_a"].iloc[24:].tolist(),
        )
        self.assertEqual(
            evaluation["baseline_predicted"].tolist(),
            dataframe["co_a"].iloc[23:-1].tolist(),
        )


class LoginAndNavigationTests(TestCase):
    def setUp(self):
        self.media_directory = TemporaryDirectory()
        media_settings = override_settings(MEDIA_ROOT=self.media_directory.name)
        media_settings.enable()
        self.addCleanup(media_settings.disable)
        self.addCleanup(self.media_directory.cleanup)
        self.officer = User.objects.create_user(
            username="officer", password="test-password-123"
        )
        UserProfile.objects.create(
            user=self.officer, role=UserProfile.ROLE_OFFICER
        )
        self.admin = User.objects.create_user(
            username="admin", password="test-password-123"
        )
        UserProfile.objects.create(user=self.admin, role=UserProfile.ROLE_ADMIN)

    def test_public_pages_and_login_role_selector(self):
        response = self.client.get(reverse("home"))
        self.assertContains(response, "Sign in to your account")
        self.assertContains(response, "Environmental Officer")
        self.assertContains(response, "Administrator")
        self.assertContains(response, reverse("about"))
        self.assertContains(response, reverse("contact"))
        self.assertContains(response, "Sign in")
        self.assertContains(
            self.client.get(reverse("about")), "Predictions are advisory"
        )
        self.assertContains(
            self.client.get(reverse("contact")), "system administrator"
        )

    def test_upload_form_accepts_large_real_dataset_size(self):
        upload = SimpleUploadedFile(
            "output.csv",
            b"record_time,co_a,hcl_a\n",
            content_type="text/csv",
        )
        upload.size = 126 * 1024 * 1024
        form = UploadDatasetForm(files={"file": upload})

        self.assertEqual(MAX_UPLOAD_SIZE, 200 * 1024 * 1024)
        self.assertTrue(form.is_valid(), form.errors)

    def test_malformed_nema_csv_keeps_valid_rows_and_reports_exclusions(self):
        source = Path(self.media_directory.name) / "output.csv"
        source.write_text(
            "record_time,co_a,hcl_a,nox_a\n"
            "2024-01-01 00:00:00,1.0,2.0,3.0\n"
            "2024-01-01 00:05:00,1.1,2.1,3.1\n"
            "2024-01-01 00:10:00,1.2,2.2,3.2\n"
            "2024-01-01 00:15:00,1.3,2.3,3.3\n"
            "2024-01-01 00:20:00,1.4,2.4,3.4\n"
            "2024-01-01 00:20:00,1.4,2.4,3.4\n"
            "2024-01-01 00:25:00,broken,broken,broken\n"
            "CORRUPTED,record,with,too,many,fields\n",
            encoding="utf-8",
        )

        dataframe = read_dataset(source)

        self.assertEqual(len(dataframe), 5)
        self.assertEqual(dataframe["co_a"].dtype.kind, "f")
        self.assertTrue(dataframe.attrs["source_recovered"])
        self.assertEqual(dataframe.attrs["source_records_excluded"], 3)

    def test_authenticated_user_root_is_still_public_login_page(self):
        self.client.force_login(self.officer)
        response = self.client.get(reverse("home"))
        self.assertContains(response, "Sign in to your account")
        self.assertNotContains(response, "WORKFLOW")
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 200)

    def test_login_verifies_role_and_redirects_to_role_dashboard(self):
        mismatch = self.client.post(
            reverse("login"),
            {
                "username": self.officer.username,
                "password": "test-password-123",
                "role": UserProfile.ROLE_ADMIN,
            },
        )
        self.assertContains(
            mismatch, "Invalid username, password, or selected role."
        )
        self.assertNotIn("_auth_user_id", self.client.session)

        officer_login = self.client.post(
            reverse("login"),
            {
                "username": self.officer.username,
                "password": "test-password-123",
                "role": UserProfile.ROLE_OFFICER,
            },
        )
        self.assertRedirects(officer_login, reverse("dashboard"))
        self.client.logout()
        admin_login = self.client.post(
            reverse("login"),
            {
                "username": self.admin.username,
                "password": "test-password-123",
                "role": UserProfile.ROLE_ADMIN,
            },
        )
        self.assertRedirects(admin_login, reverse("admin_dashboard"))

    def test_officer_cannot_open_administrator_pages(self):
        self.client.force_login(self.officer)
        names = (
            "users", "admin_dashboard", "models", "admin_datasets",
            "admin_reports", "user_activity", "audit_log", "system_settings",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 302)

    def test_administrator_pages_and_sidebar_are_available(self):
        self.client.force_login(self.admin)
        names = (
            "users", "admin_dashboard", "models", "admin_datasets",
            "admin_reports", "user_activity", "audit_log", "system_settings",
            "manual_data_entry",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 200)
        self.assertContains(
            self.client.get(reverse("admin_dashboard")), "Environmental Officers"
        )
        dashboard = self.client.get(reverse("admin_dashboard"))
        for action in (
            "manual_data_entry",
            "user_activity",
            "audit_log",
            "system_settings",
        ):
            self.assertContains(dashboard, reverse(action))
        self.assertContains(dashboard, "Recent System Activity")

    def test_admin_dashboard_combines_saved_dataset_and_account_activities(self):
        Dataset.objects.create(
            name="activity.csv",
            uploaded_by=self.officer,
            row_count=5,
            column_count=3,
        )
        AuditEvent.objects.create(
            actor=self.admin,
            action="officer_created",
            entity_type="User",
            entity_id=self.officer.id,
        )
        self.client.force_login(self.admin)

        response = self.client.get(reverse("admin_dashboard"))

        self.assertContains(response, "Dataset added")
        self.assertContains(response, "Officer created")
        self.assertContains(response, reverse("admin_datasets"))
        self.assertContains(response, reverse("audit_log"))

    def test_manual_data_entry_saves_keyed_records_as_workflow_dataset(self):
        self.client.force_login(self.officer)
        response = self.client.get(reverse("manual_data_entry"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Add record")
        self.assertContains(response, "co_a")

        payload = {
            "columns": ["co_a", "hcl_a"],
            "row_count": "5",
        }
        for row_number in range(5):
            payload[f"row_{row_number}_record_time"] = (
                f"2026-12-01T10:{row_number:02d}"
            )
            payload[f"row_{row_number}_co_a"] = str(1.0 + row_number)
            payload[f"row_{row_number}_hcl_a"] = str(2.0 + row_number)

        response = self.client.post(reverse("manual_data_entry"), payload)

        self.assertRedirects(response, reverse("data_preview"))
        dataset = Dataset.objects.get(uploaded_by=self.officer)
        self.assertEqual(dataset.name.split("_")[0], "manual")
        self.assertEqual(dataset.row_count, 5)
        self.assertEqual(dataset.columns, ["record_time", "co_a", "hcl_a"])
        self.assertEqual(dataset.preprocessing_summary["entry_method"], "manual")
        workflow = Workflow.objects.get(user=self.officer)
        self.assertEqual(workflow.dataset_id, dataset.id)
        self.assertEqual(workflow.completed_stage, 1)
        self.assertTrue(AuditEvent.objects.filter(action="dataset_entered_manually").exists())

        self.client.force_login(self.admin)
        admin_payload = {
            "columns": ["co_a", "hcl_a"],
            "row_count": "5",
        }
        for row_number in range(5):
            admin_payload[f"row_{row_number}_record_time"] = (
                f"2026-12-02T10:{row_number:02d}"
            )
            admin_payload[f"row_{row_number}_co_a"] = str(3.0 + row_number)
            admin_payload[f"row_{row_number}_hcl_a"] = str(4.0 + row_number)
        response = self.client.post(
            reverse("manual_data_entry"), admin_payload
        )

        self.assertRedirects(response, reverse("admin_datasets"))
        self.assertEqual(
            Dataset.objects.filter(uploaded_by=self.admin).count(),
            1,
        )

    def test_admin_creation_form_can_only_create_environmental_officers(self):
        self.client.force_login(self.admin)
        response = self.client.post(
            reverse("users"),
            {
                "full_name": "Rita Officer",
                "email": "rita@example.test",
                "username": "rita-officer",
                "password": "SafePassword123",
                "confirm_password": "SafePassword123",
                "department": "Compliance",
                "is_active": "True",
                "role": UserProfile.ROLE_ADMIN,
            },
        )
        self.assertRedirects(response, reverse("users"))
        created = User.objects.get(username="rita-officer")
        self.assertEqual(created.profile.role, UserProfile.ROLE_OFFICER)
        self.assertEqual(created.profile.department, "Compliance")
        self.assertTrue(created.is_active)
        self.assertTrue(AuditEvent.objects.filter(action="officer_created").exists())
        self.client.logout()
        sign_in = self.client.post(
            reverse("login"),
            {
                "username": "rita-officer",
                "password": "SafePassword123",
                "role": UserProfile.ROLE_OFFICER,
            },
        )
        self.assertRedirects(sign_in, reverse("dashboard"))
        self.client.logout()
        self.client.force_login(self.admin)
        self.client.post(reverse("officer_status", args=[created.id]))
        created.refresh_from_db()
        self.assertFalse(created.is_active)

    def test_officer_upload_is_owner_bound_and_later_urls_cannot_be_skipped(self):
        self.client.force_login(self.officer)
        unavailable_pages = (
            "data_preview",
            "preprocess",
            "predict",
            "prediction_results",
            "visualize",
            "reports",
            "history",
        )
        for page_name in unavailable_pages:
            with self.subTest(page_name=page_name):
                response = self.client.get(reverse(page_name))
                self.assertRedirects(response, reverse("upload"))
        content = (
            "record_time,co_a,hcl_a\n"
            "2024-01-01 00:00:00,1.2,2.1\n"
            "2024-01-01 00:05:00,1.3,2.0\n"
            "2024-01-01 00:10:00,1.4,2.2\n"
            "2024-01-01 00:15:00,1.5,2.3\n"
            "2024-01-01 00:20:00,1.6,2.4\n"
        )
        upload = SimpleUploadedFile(
            "output.csv", content.encode(), content_type="text/csv"
        )
        response = self.client.post(reverse("upload"), {"file": upload})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response["Location"], reverse("data_preview"))
        preview_response = self.client.get(reverse("data_preview"))
        self.assertContains(preview_response, "Dataset uploaded:")
        workflow = Workflow.objects.get(user=self.officer)
        self.assertEqual(workflow.dataset.uploaded_by, self.officer)
        self.assertEqual(workflow.dataset.validation_status, "VALID")
        self.assertEqual(workflow.completed_stage, 1)
        self.assertTrue(
            workflow.dataset.file.storage.exists(workflow.dataset.file.name)
        )

    def test_complete_officer_flow_through_prediction_visualization_and_exports(self):
        self.client.force_login(self.officer)
        rows = [
            f"2024-01-01 00:{i:02d}:00,{i + 1.0},{i * 1.7 + 2.0},{i * 2.2 + 3.0}"
            for i in range(12)
        ]
        content = "record_time,co_a,hcl_a,nox_a\n" + "\n".join(rows)
        upload = SimpleUploadedFile(
            "output.csv", content.encode(), content_type="text/csv"
        )
        self.client.post(reverse("upload"), {"file": upload})
        self.assertEqual(self.client.get(reverse("data_preview")).status_code, 200)
        self.assertEqual(self.client.get(reverse("preprocess")).status_code, 200)
        settings_response = self.client.get(reverse("predict"))
        self.assertContains(settings_response, "Nitrogen oxide concentration")
        self.assertContains(settings_response, "(nox_a)")
        response = self.client.post(
            reverse("predict"),
            {
                "algorithm": "LINEAR_REGRESSION",
                "target_column": "nox_a",
                "feature_columns": ["co_a", "hcl_a"],
            },
        )
        self.assertRedirects(response, reverse("prediction_results"))
        self.assertEqual(self.client.get(reverse("prediction_results")).status_code, 200)
        workflow = Workflow.objects.get(user=self.officer)
        workflow.refresh_from_db()
        self.assertEqual(
            workflow.prediction.processing_run_id, workflow.processing_run_id
        )
        self.assertEqual(workflow.prediction.dataset_id, workflow.dataset_id)
        self.assertEqual(workflow.model.target_column, "nox_a")
        self.assertEqual(
            workflow.model.feature_columns,
            ["nox_a__previous_record", "co_a", "hcl_a"],
        )
        self.assertIsNone(workflow.prediction.actual_value)
        self.assertEqual(
            workflow.prediction.evaluation["forecast_horizon_records"], 1
        )
        self.assertEqual(
            workflow.prediction.evaluation["validation_strategy"],
            "chronological_80_20",
        )
        self.assertContains(
            self.client.get(reverse("prediction_results")),
            "Next-record Forecast",
        )
        self.assertContains(
            self.client.get(reverse("prediction_results")),
            "Forecast-based guidance",
        )
        self.assertNotContains(
            self.client.get(reverse("prediction_results")),
            "not a compliance determination",
        )
        results_response = self.client.get(reverse("prediction_results"))
        self.assertContains(results_response, "Carry-forward baseline")
        self.assertContains(results_response, "Model performance")
        self.assertContains(results_response, "Forecast and evaluation charts")
        self.assertContains(results_response, "Next-record Forecast")
        self.assertTrue(workflow.model.model_file)
        self.assertTrue(
            workflow.model.model_file.storage.exists(workflow.model.model_file.name)
        )
        with patch(
            "core.views.read_dataset",
            side_effect=AssertionError(
                "Visualization should reuse the saved holdout evaluation."
            ),
        ):
            visualization_response = self.client.get(reverse("visualize"))
        self.assertEqual(visualization_response.status_code, 200)
        self.assertContains(visualization_response, 'href="?view=emissions"')
        self.assertContains(visualization_response, 'href="?view=oxygen"')
        self.assertContains(visualization_response, 'href="?view=fuel"')
        self.assertContains(visualization_response, 'href="?view=trends"')
        for selected_view in ("oxygen", "fuel", "trends"):
            with self.subTest(visualization_view=selected_view):
                tab_response = self.client.get(
                    reverse("visualize"), {"view": selected_view}
                )
                self.assertEqual(tab_response.status_code, 200)
                self.assertContains(tab_response, 'aria-selected="true"')
        emissions_response = self.client.get(
            reverse("visualize"), {"view": "emissions"}
        )
        self.assertEqual(emissions_response.status_code, 200)
        self.assertContains(emissions_response, "Historical emissions-tag data")
        self.assertContains(emissions_response, "nox_a")
        workflow.refresh_from_db()
        self.assertTrue(workflow.visualization_completed)
        self.assertEqual(
            self.client.post(reverse("generate_report"), {}).status_code, 302
        )
        workflow.refresh_from_db()
        self.assertEqual(workflow.report.prediction_id, workflow.prediction_id)
        self.assertEqual(workflow.report.visualization_id, workflow.visualization_id)
        for export_name in ("download_excel", "download_pdf"):
            response = self.client.get(
                reverse(export_name, args=[workflow.report_id])
            )
            self.assertEqual(response.status_code, 200)
        self.assertTrue(
            AuditEvent.objects.filter(action="report_generated").exists()
        )

    def test_history_displays_all_saved_predictions(self):
        self.client.force_login(self.officer)
        dataset = Dataset.objects.create(
            name="history.csv",
            uploaded_by=self.officer,
        )
        Workflow.objects.create(user=self.officer, completed_stage=6)
        for _ in range(101):
            Prediction.objects.create(
                dataset=dataset,
                target_column="co_a",
                created_by=self.officer,
                evaluation={"R2": 0.5, "RMSE": 1.0},
            )

        response = self.client.get(reverse("history"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["rows"]), 101)
        self.assertContains(response, "50.0%")
