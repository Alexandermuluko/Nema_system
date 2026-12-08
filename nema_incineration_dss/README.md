# NEMA Hazardous Waste Incineration ML Decision Support System

A Django + scikit-learn decision-support prototype based on the supplied Dedan Kimathi University of Technology proposal and the 15-screen UI reference.

See [SYSTEM_GUIDE.md](SYSTEM_GUIDE.md) for the application workflow, verified and unverified dataset attribute names, interactive visualization tabs, model/evaluation details, accuracy-check commands, and data loader.

## Project basis

The supplied proposal specifies:
- Django + Python backend
- Pandas/NumPy for data processing
- scikit-learn for machine learning
- Matplotlib/Plotly for visualisation
- CSV/Excel uploads
- Environmental Officer and System Administrator roles
- preprocessing, prediction, charts, reports, history and model management
- no real-time control and no automatic control of incineration equipment

The application implements those modules while keeping the prediction target configurable because the supplied `output.csv` column names are process tags rather than self-describing business labels.

## Included data

`data/output.csv` contains the requested header:

`record_time, aicsa_071, co_a, f051_sp_int, f052_sp_int, f081_sp_int, hcl_a, hf_a, jz_zl, nox_a, p062a_sp_int, p062b_sp_int, p071a_sp_int, p071b_sp_int, si02_a, so2_a, tia_051, tia_057, tia_075, ti_053, yyz_wf_t_rc, i052`

The supplied real `output.csv` has been integrated. During inspection, the file contained a clean, consistently structured portion followed by a corrupted tail. The packaged `data/output.csv` contains the 314,924 fully valid records ending at `2024-10-10 23:35:20`. The original uploaded file should be retained separately as the raw source; do not claim the corrupted tail as valid measurements.

For a complete local demonstration without the supplied dataset, run:

    python manage.py seed_demo_data

This generates synthetic records only for software testing.

### End-to-end test dataset

`data/demo_test_dataset.csv` is a small, deterministic, synthetic CSV that can
be uploaded through the normal officer workflow to demonstrate preview,
preprocessing, prediction, visualization, and report generation. Sign in as an
Environmental Officer, upload this CSV, then complete each workflow step. It
contains 120 records and the configured process-tag headers expected by the
upload validator.

These are fabricated software-test values, not NEMA records, certified
measurements, or operational guidance. Do not use them to evaluate or control
incineration equipment. Uploading the CSV exercises the application's model
training flow; it does not change or retrain any model until the prediction
step is submitted.

Environmental Officers and Administrators can also use **Enter Measurements**
to key in timestamped records. Select at least two configured process
parameters and enter at least five records; the saved dataset follows the same
preview, preprocessing, and forecast workflow as an uploaded CSV.

## Quick start

1. Create and activate a virtual environment.
2. Install packages:

    pip install -r requirements.txt

3. Copy `.env.example` to `.env`.

4. For the fastest development setup, leave:

    DB_ENGINE=sqlite

5. Create database tables:

    python manage.py migrate

6. Create an administrator:

    python manage.py createsuperuser

7. Optional demo data:

    python manage.py seed_demo_data

8. Run:

    python manage.py runserver
http://127.0.0.1:8000
9. Open `/` to reach the Login screen. After signing in, the app opens the dashboard at `/dashboard/`.

### Admin-created officer sign-in

Administrators create Environmental Officer accounts from User Management. New accounts default to **Active** unless the administrator explicitly selects **Inactive**. The officer signs in with the created username/password and chooses **Environmental Officer** as the role. Selecting Administrator does not grant admin access; the selected role must match the account's stored role.

## PostgreSQL

For Neon or another provider that supplies a PostgreSQL connection URL, set
`DATABASE_URL` in `.env`. Neon setup populates this variable automatically:

    DATABASE_URL=postgresql://user:password@host/database?sslmode=require

When `DATABASE_URL` is set, it takes precedence over `DB_ENGINE` and the
individual `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, and `DB_PORT`
settings. Keep the URL secret; do not commit `.env`.

For Vercel deployments, Django detects Vercel's deployment environment and
disables debug pages by default. It also adds deployment, project, and branch
hostnames supplied by Vercel to `ALLOWED_HOSTS`. The corresponding HTTPS
origins are trusted automatically and combined with any comma-separated
`CSRF_TRUSTED_ORIGINS` values configured in Vercel. For local-network access
from a phone, set both `ALLOWED_HOSTS` to include the computer's LAN IP and
`CSRF_TRUSTED_ORIGINS` to the full browser origin, including scheme and port,
for example `http://192.168.1.8:8000`.

Alternatively, configure PostgreSQL with individual variables:

    DB_ENGINE=postgresql
    DB_NAME=nema_dss
    DB_USER=postgres
    DB_PASSWORD=your_password
    DB_HOST=127.0.0.1
    DB_PORT=5432

Then:

    python manage.py migrate
    python manage.py createsuperuser
    python manage.py runserver

The `database/schema.sql` file is provided as a reference/initialisation script for the application tables. Django migrations remain the authoritative schema mechanism.

## Persistent uploads on Vercel

Vercel's application directory is read-only. Do not use the local
`FileSystemStorage` for uploaded files in a Vercel deployment. Provision the
`nema-dss-files` bucket on the Neon branch used by the app, then set these
environment variables for the Vercel deployment (Production, Preview, and
Development as needed):

    AWS_ACCESS_KEY_ID=<Neon storage credential>
    AWS_SECRET_ACCESS_KEY=<Neon storage secret>
    AWS_ENDPOINT_URL_S3=<Neon S3 endpoint>
    AWS_REGION=<Neon storage region>
    AWS_STORAGE_BUCKET_NAME=nema-dss-files
    DEBUG=False

Use the S3-compatible endpoint and credentials from Neon Object Storage; do
not use the Postgres `DATABASE_URL` as storage credentials. Redeploy after
adding or changing environment variables. Without these settings, the app
rejects uploads with a configuration message rather than attempting to write
to Vercel's read-only application directory. Vercel's function request-size
limits may also prevent uploads near the app's 200 MB UI limit; large files
need a direct-to-object-storage upload flow.

## CSV upload

The UI accepts CSV and Excel files up to 200 MB. The supplied working `data/output.csv` is approximately 126 MB, so it now fits within the upload limit. After upload, the file is stored under `MEDIA_ROOT`, attached to the signed-in officer's active workflow, previewed/validated, and passed through preprocessing and prediction without asking the user to upload it again.

The application:
- validates uploaded files
- parses dates where possible
- removes duplicate rows
- handles numeric missing values using median imputation
- one-hot encodes categorical values
- scales values where required by the selected model
- evaluates forecasts with a chronological 80/20 train-test split
- stores preprocessing metadata

## Prediction design

The UI lets the user select:
- algorithm: Random Forest Regressor or Linear Regression
- target parameter
- input features

The supplied process-tag definitions are recorded in `config/column_mapping.json` and explained in [SYSTEM_GUIDE.md](SYSTEM_GUIDE.md). The officer selects a numeric target and inputs. The system forecasts the target in the next available record using a chronological holdout and automatically includes the target's latest observed value as a lag feature. The supplied definitions do not identify dedicated oxygen or fuel-consumption columns.

The local retraining command uses Linear Regression by default and trains against `data/output.csv` without uploading the source file. It reports MAE, RMSE, R², and a carry-forward baseline using a chronological 80/20 holdout. R² is variance explained, not classification accuracy or a guarantee of longer-term performance. Run:

    python manage.py train_forecast --target aicsa_071

The fitted model is saved locally to `media/models/aicsa_071_next_record.joblib`; its evaluation metrics are included in the bundle. This local command does not create database history or upload data/model files to Neon. The normal officer workflow continues to save uploaded files and prediction history to the configured storage.

`config/column_mapping.json` provides display labels for the supplied tag definitions. Units, sensor locations, calibration, and emission averaging basis still need confirmation from the plant data owner before operational or compliance use.

## Safety / scope

This is a research/academic decision-support application. It is not an automatic incinerator controller and does not send commands to plant equipment. Predictions are advisory and depend on the quality and representativeness of historical data.

## UI

The frontend follows the supplied reference: purple header/sidebar, NEMA branding text, numbered workflow:
1 Login
2 Dashboard
3 Upload Dataset
4 Data Preview
5 Data Preprocessing
6 Prediction Settings
7 Prediction Results
8 Visualization / Charts
9 Generate Report
10 Report Preview
11 Download / Export Report
12 Prediction History
13 Admin Dashboard
14 User Management
15 Model Management

## Main URLs

- `/` login screen
- `/login/` login screen
- `/dashboard/` authenticated dashboard
- `/about/` system scope and proposal workflow
- `/contact/` support and safety guidance
- `/upload/`
- `/preprocess/`
- `/predict/`
- `/visualize/`
- `/reports/`
- `/history/`
- `/admin-dashboard/`
- `/users/`
- `/models/`
- `/django-admin/`
