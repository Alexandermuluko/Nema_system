# NEMA Incineration Decision-Support System

## What the system does

This is a Django web application for authenticated Environmental Officers and
Administrators. An officer uploads a historical CSV/Excel dataset, previews and
validates it, preprocesses it, chooses a numeric prediction target and input
features, and selects a regression model. The application evaluates a
chronological holdout, forecasts the target at the next available record, and
saves the model, prediction, charts, report, and workflow history. Administrators
manage officer accounts, datasets, reports, and model records.

The application is advisory software. It does not control incinerator equipment
or certify environmental compliance. Forecast quality depends on the accuracy,
units, representativeness, and time ordering of the source measurements.

## Prediction target and dataset attributes

The prediction target is selected from the numeric columns in the uploaded
dataset; `aicsa_071` is the default for the local retraining command, not the
only target the application can forecast. Each forecast is for the next
available record. The previous observed value of the selected target is
automatically included as a lag feature.

The packaged data has these columns. The definitions below come from the
provided process-tag dictionary. The source does not specify measurement units,
sensor locations, calibration, or emission averaging basis, so those details
must still be confirmed before operational or compliance use.

| Dataset attribute | Full name / interpretation |
|---|---|
| `record_time` | Timestamp of the measurement. |
| `aicsa_071` | Flue gas SO2-equivalent concentration. |
| `co_a` | Carbon monoxide concentration. |
| `f051_sp_int` | Grate speed / F051 setting. |
| `f052_sp_int` | Grate speed / F052 setting. |
| `f081_sp_int` | Fan control / F081 setting. |
| `hcl_a` | Hydrogen chloride concentration. |
| `hf_a` | Hydrogen fluoride concentration. |
| `jz_zl` | Slag mass / slag quality indicator. |
| `nox_a` | Nitrogen oxide concentration (NOx). |
| `p062a_sp_int` | Control coefficient / parameter P062A. |
| `p062b_sp_int` | Control coefficient / parameter P062B. |
| `p071a_sp_int` | Control setting / parameter P071A. |
| `p071b_sp_int` | Control setting / parameter P071B. |
| `si02_a` | Silicon dioxide value (SiO2). |
| `so2_a` | Sulfur dioxide concentration. |
| `tia_051` | Temperature sensor TIA-051. |
| `tia_057` | Temperature sensor TIA-057. |
| `tia_075` | Temperature sensor TIA-075. |
| `ti_053` | Furnace temperature sensor TI-053. |
| `yyz_wf_t_rc` | Exhaust gas recovery temperature. |
| `i052` | Current / electrical current reading. |

The supplied tag definitions do not identify a dedicated oxygen concentration
or fuel-consumption column. Those visualization tabs therefore explain that no
matching field is configured rather than assigning a potentially misleading
tag.

The suggested process-input group is `f051_sp_int`, `f052_sp_int`,
`f081_sp_int`, `p062a_sp_int`, `p062b_sp_int`, `p071a_sp_int`, and
`p071b_sp_int`. Other listed numeric attributes are described as outputs or
predicted values in the supplied tag definitions. The application still allows
any numeric column to be selected as the target or an input feature.

## Visualization controls

The visualization-page controls are tabs:

- **Target column** shows the target's observed-value distribution and, when
  available, Random Forest feature importance.
- **Emissions** plots the historical values for available `aicsa_071`, `co_a`,
  `hcl_a`, `hf_a`, `nox_a`, and `so2_a` columns from up to the latest 2,000
  records. Each series has its own vertical scale because measurement units
  are not specified.
  This is historical source data, not a forecast of every emission.
- **Oxygen** and **Fuel** explain that no source column has been verified for
  those concepts. They do not guess a mapping.
- **Trends** shows actual versus forecast values for the selected target on the
  chronological evaluation holdout.

## Machine-learning model and evaluation

The prediction form offers:

- **Linear Regression**, the default for a new prediction workflow.
- **Random Forest Regressor**, implemented with 100 trees, maximum depth 16,
  minimum leaf size 3, square-root feature sampling, and a fixed random seed.

Both options perform regression for a one-record-ahead forecast. The model
pipeline cleans duplicate records, converts timestamps, imputes missing
numeric values with column medians, scales numeric inputs, and adds the
previous target value as a lag feature. Evaluation uses the first 80% of
time-ordered forecast pairs for training and the final 20% for testing; it is
not a randomized split. The reported carry-forward baseline helps show whether
the selected model improves on simply reusing the latest target observation.

Run this from the Django project directory (`nema_incineration_dss`) to train
and report holdout metrics against the packaged real dataset:

```powershell
python manage.py train_forecast --source data/output.csv --target aicsa_071 --algorithm LINEAR_REGRESSION
```

To evaluate Random Forest with the same chronological strategy:

```powershell
python manage.py train_forecast --source data/output.csv --target aicsa_071 --algorithm RANDOM_FOREST
```

The command reports **MAE** (Mean Absolute Error), **RMSE** (Root Mean Squared
Error), **R²** (coefficient of determination / variance explained), the
carry-forward baseline, and training/testing row counts. R² is not
classification accuracy. These holdout metrics are estimates on this dataset,
not a guarantee of future performance or an independent validation against
another plant or time period. The saved model artifact is local and is not
automatically uploaded by this management command.

### Latest real-data evaluation

Evaluation run on 2026-11-23 using `data/output.csv`, target `aicsa_071`, all
other numeric process tags as features, and the same chronological split for
both algorithms (251,938 training rows; 62,985 testing rows):

| Algorithm | MAE | RMSE | R² | Carry-forward MAE | Carry-forward R² |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.007597 | 0.056071 | 0.998857 | 0.006790 | 0.998856 |
| Random Forest Regressor | 0.370703 | 0.546790 | 0.891296 | 0.006790 | 0.998856 |

For this target and split, the high R² is largely explained by short-term
persistence. Linear Regression did not beat the carry-forward baseline on MAE,
and Random Forest performed substantially worse. These are one-record-ahead
results for this dataset only; the target's measurement units are not supplied.
Do not treat the R² values as percentage accuracy or as proof of compliance or
generalization to another time period or facility.

The application workflow trains the selected algorithm when the officer
submits prediction settings. The command above is for reproducible local
evaluation and does not create an officer's prediction-history record.

## Decision-support advice

The result page presents a separate, rule-based note alongside the model
forecast:

- It states whether the forecast is above, below, or equal to the latest
  observed value, then recommends reviewing the recent measurements and trend.
- It compares holdout MAE with the carry-forward baseline when that baseline is
  available. A negative holdout R² or failure to improve on the baseline is
  explicitly flagged as a reason for caution.
- It does not claim a calibrated confidence score or prediction interval.
- It does not use arbitrary legal/operating thresholds or tell an officer to
  change equipment settings. No verified thresholds or units are configured.

The target values, names, and units must be validated with the plant/data owner.
Add threshold-based warnings only after the applicable standard, measurement
basis, averaging period, units, and operating conditions have been verified and
configured. Advice is informational decision support, not a compliance ruling
or an automatic control action.

## Data loader

The shared loader is [`read_dataset`](core/ml.py). It reads CSV and Excel files,
supports Django storage streams (including non-seekable streams), and has a
restricted recovery path for malformed files that match the configured NEMA
timestamp/process-tag format. That path preserves the uploaded source and
reports excluded rows; it does not reconstruct corrupted measurements.

This is the loader implementation (it uses the separate
`_read_recoverable_nema_csv` helper for the narrowly scoped corrupted-CSV case):

```python
def read_dataset(source):
    is_path = isinstance(source, (str, Path))
    name = source if is_path else getattr(source, "name", "")
    suffix = Path(name).suffix.lower()
    stream = source
    close_stream = False

    if not is_path:
        seekable = getattr(source, "seekable", None)
        if callable(seekable) and not seekable():
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    local_path = Path(temp_dir) / f"dataset{suffix}"
                    with local_path.open("wb") as local_copy:
                        shutil.copyfileobj(source, local_copy)
                    return read_dataset(local_path)
            finally:
                source.close()
        if hasattr(source, "open"):
            stream = source.open("rb")
            close_stream = True
        elif hasattr(source, "seek"):
            source.seek(0)

    try:
        if suffix == ".csv":
            try:
                return pd.read_csv(source if is_path else stream)
            except (pd.errors.ParserError, UnicodeDecodeError) as error:
                if is_path:
                    return _read_recoverable_nema_csv(Path(source), error)
                with tempfile.TemporaryDirectory() as temp_dir:
                    local_path = Path(temp_dir) / "dataset.csv"
                    with local_path.open("wb") as local_copy:
                        stream.seek(0)
                        shutil.copyfileobj(stream, local_copy)
                    return _read_recoverable_nema_csv(local_path, error)
        return pd.read_excel(source if is_path else stream)
    finally:
        if close_stream:
            stream.close()
```

This abbreviated example highlights the format dispatch; the complete
implementation, including non-seekable stream handling and safe recovery, is in
[`core/ml.py`](core/ml.py). Dataset uploads are validated and saved through the
normal application workflow; the retraining command reads the source directly
and saves its model locally.

## Main workflow

1. Sign in with an officer or administrator account.
2. The officer uploads a CSV/Excel dataset; the system validates columns and
   displays a preview.
3. Preprocessing records duplicate, missing-value, and row-count information.
4. The officer selects a numeric target, input features, and regression model.
5. The system evaluates a chronological holdout, forecasts the next record, and
   saves results and metrics.
6. The officer views parameter, emission-history, and holdout-trend visualizations,
   then generates and downloads reports.
7. Administrators manage users and review stored system activity.

For Vercel deployments, the database and uploaded files must use configured
persistent services. Local SQLite, local media storage, and the packaged
training CSV are not substitutes for production persistence.
