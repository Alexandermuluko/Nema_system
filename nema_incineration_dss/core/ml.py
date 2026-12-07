from pathlib import Path
import json
import shutil
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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


def _read_recoverable_nema_csv(path, original_error):
    """Recover valid configured NEMA rows after a malformed CSV record.

    The source file is never changed. This path is deliberately restricted to
    the configured timestamp + process-tag format so arbitrary CSVs are not
    silently accepted with skipped rows.
    """
    mapping_path = Path(__file__).resolve().parent.parent / "config" / "column_mapping.json"
    try:
        with mapping_path.open(encoding="utf-8") as mapping_file:
            configured_columns = set(json.load(mapping_file))
        header = pd.read_csv(path, nrows=0, encoding_errors="replace")
    except (OSError, ValueError, pd.errors.ParserError):
        raise original_error

    columns = {str(column).strip() for column in header.columns}
    recognized_tags = sorted((columns & configured_columns) - {"record_time"})
    if "record_time" not in columns or len(recognized_tags) < 2:
        raise original_error

    recovered = pd.read_csv(
        path,
        on_bad_lines="skip",
        encoding_errors="replace",
        low_memory=False,
    )
    recovered.columns = [str(column).strip() for column in recovered.columns]
    timestamps = pd.to_datetime(recovered["record_time"], errors="coerce")
    numeric_tags = recovered[recognized_tags].apply(pd.to_numeric, errors="coerce")
    valid_rows = timestamps.notna() & numeric_tags.notna().all(axis=1)
    recovered = recovered.loc[valid_rows].copy()
    numeric_tags = numeric_tags.loc[valid_rows]
    if recovered.empty:
        raise original_error

    unique_rows = ~recovered.duplicated(keep="first")
    recovered = recovered.loc[unique_rows].copy()
    numeric_tags = numeric_tags.loc[recovered.index]
    recovered = recovered.reset_index(drop=True)
    for column in recognized_tags:
        recovered[column] = numeric_tags[column].to_numpy()

    # Count malformed rows skipped by the CSV parser as well as invalid parsed
    # rows. The supplied file is a one-record-per-line CSV.
    with path.open("rb") as source:
        source_data_lines = max(sum(1 for _ in source) - 1, 0)
    excluded_rows = max(source_data_lines - len(recovered), 0)
    recovered.attrs["source_records_excluded"] = excluded_rows
    recovered.attrs["source_recovered"] = True
    return recovered

def clean_dataset(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates()
    if "record_time" in df.columns:
        df["record_time"] = pd.to_datetime(df["record_time"], errors="coerce")
        # Numeric timestamp feature, while retaining the original column for display.
        df["record_time_unix"] = pd.to_numeric(df["record_time"].astype("int64"), errors="coerce") / 10**9
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().all():
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(df[col].median())
    # Convert non-numeric fields into stable string categories.
    for col in df.columns:
        if col not in numeric and col != "record_time":
            df[col] = df[col].fillna("Unknown").astype(str)
    return df

def train_regressor(df, target, features, algorithm):
    work = clean_dataset(df)
    if target not in work.columns:
        raise ValueError("Target column not found.")
    features = [f for f in features if f in work.columns and f != target]
    if not features:
        raise ValueError("Select at least one feature other than the target.")

    X = work[features].copy()
    y = pd.to_numeric(work[target], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    if len(y) < 5:
        raise ValueError("At least 5 valid target records are required for training.")

    # Keep the implementation deterministic for repeatable academic evaluation.
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in categorical]
    X = pd.get_dummies(X, columns=categorical, dummy_na=True)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    if numeric:
        X[numeric] = scaler.fit_transform(X[numeric])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    if algorithm == "LINEAR_REGRESSION":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
    }
    bundle = {
        "model": model,
        "features": list(X.columns),
        "raw_features": features,
        "numeric_features": numeric,
        "scaler": scaler,
        "target": target,
    }
    return bundle, metrics, pd.DataFrame({"actual": y_test.values, "predicted": pred})


def train_next_record_regressor(df, target, features, algorithm):
    work = df.copy()
    work.columns = [str(column).strip() for column in work.columns]
    work = work.drop_duplicates()
    if target not in work.columns:
        raise ValueError("Target column not found.")

    features = list(dict.fromkeys(
        feature for feature in features if feature in work.columns and feature != target
    ))
    if not features:
        raise ValueError("Select at least one feature other than the target.")
    if "record_time" in work.columns:
        work["record_time"] = pd.to_datetime(work["record_time"], errors="coerce")
        work = work.loc[work["record_time"].notna()].sort_values(
            "record_time", kind="mergesort"
        )
        work = work.reset_index(drop=True)
    if work.empty:
        raise ValueError("No rows with valid timestamps are available for forecasting.")

    target_values = pd.to_numeric(work[target], errors="coerce")
    feature_values = pd.DataFrame(index=work.index)
    for feature in features:
        values = pd.to_numeric(work[feature], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() == 0:
            raise ValueError(f"Input feature '{feature}' has no numeric values.")
        feature_values[feature] = values
    target_values = target_values.replace([np.inf, -np.inf], np.nan)
    if target_values.notna().sum() < 5:
        raise ValueError("At least 5 valid target records are required.")

    lag_feature = f"{target}__previous_record"
    if lag_feature in features or lag_feature in work.columns:
        raise ValueError("Target column conflicts with the generated lag feature.")

    next_target = target_values.shift(-1)
    valid = target_values.notna() & next_target.notna()
    raw_features = [lag_feature, *features]
    X = feature_values.loc[valid].copy()
    X.insert(0, lag_feature, target_values.loc[valid])
    y = next_target.loc[valid]
    next_record_time = (
        work["record_time"].shift(-1).loc[valid]
        if "record_time" in work.columns
        else None
    )

    if len(y) < 5:
        raise ValueError("At least 5 adjacent valid target records are required.")

    split = int(len(y) * 0.80)
    if split < 2 or split >= len(y):
        raise ValueError("Not enough records for a chronological train/test split.")

    def create_model():
        if algorithm == "LINEAR_REGRESSION":
            return LinearRegression()
        if algorithm == "RANDOM_FOREST":
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )
        raise ValueError("Select a supported regression algorithm.")

    train_X, test_X = X.iloc[:split], X.iloc[split:]
    train_y, test_y = y.iloc[:split], y.iloc[split:]
    training_imputation = train_X.median()
    if training_imputation.isna().any():
        empty_features = training_imputation[training_imputation.isna()].index.tolist()
        raise ValueError(
            "Training data has no usable values for input feature(s): "
            + ", ".join(empty_features)
        )
    train_X = train_X.fillna(training_imputation)
    test_X = test_X.fillna(training_imputation)
    validation_scaler = StandardScaler().fit(train_X)
    validation_model = create_model()
    validation_train_X = pd.DataFrame(
        validation_scaler.transform(train_X),
        columns=raw_features,
        index=train_X.index,
    )
    validation_test_X = pd.DataFrame(
        validation_scaler.transform(test_X),
        columns=raw_features,
        index=test_X.index,
    )
    validation_model.fit(validation_train_X, train_y)
    test_predictions = validation_model.predict(validation_test_X)
    persistence_predictions = X.iloc[split:][lag_feature].to_numpy()
    metrics = {
        "MAE": float(mean_absolute_error(test_y, test_predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(test_y, test_predictions))),
        "R2": float(r2_score(test_y, test_predictions)),
        "persistence_baseline_MAE": float(
            mean_absolute_error(test_y, persistence_predictions)
        ),
        "persistence_baseline_RMSE": float(
            np.sqrt(mean_squared_error(test_y, persistence_predictions))
        ),
        "persistence_baseline_R2": float(
            r2_score(test_y, persistence_predictions)
        ),
        "training_rows": int(len(train_y)),
        "testing_rows": int(len(test_y)),
        "prediction_mode": "next_record",
        "forecast_horizon_records": 1,
        "validation_strategy": "chronological_80_20",
        "validation_preprocessing": (
            "Median imputation and feature scaling fitted on training rows only"
        ),
        "target_scale": "original dataset scale; target is not transformed",
    }

    final_imputation = X.median()
    if final_imputation.isna().any():
        empty_features = final_imputation[final_imputation.isna()].index.tolist()
        raise ValueError(
            "Training data has no usable values for input feature(s): "
            + ", ".join(empty_features)
        )
    final_X = X.fillna(final_imputation)
    scaler = StandardScaler().fit(final_X)
    model = create_model()
    model.fit(
        pd.DataFrame(
            scaler.transform(final_X), columns=raw_features, index=X.index
        ),
        y,
    )
    bundle = {
        "model": model,
        "features": raw_features,
        "raw_features": raw_features,
        "numeric_features": raw_features,
        "scaler": scaler,
        "imputation_values": final_imputation.to_dict(),
        "target": target,
        "target_lag_feature": lag_feature,
        "selected_features": features,
        "prediction_mode": "next_record",
        "forecast_horizon_records": 1,
        "metrics": metrics,
    }
    evaluation_data = {
        "actual": test_y.to_numpy(),
        "predicted": test_predictions,
        "baseline_predicted": persistence_predictions,
    }
    if next_record_time is not None:
        evaluation_data["record_time"] = (
            next_record_time.iloc[split:].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
        )
    evaluation = pd.DataFrame(evaluation_data)
    evaluation.attrs["training_imputation_values"] = training_imputation.to_dict()
    return bundle, metrics, evaluation


def predict_next_record(bundle, row):
    target = bundle["target"]
    lag_feature = bundle["target_lag_feature"]
    if target not in row:
        raise ValueError(f"The latest record is missing target column '{target}'.")
    input_row = dict(row)
    input_row[lag_feature] = row[target]
    return predict_one(bundle, input_row)


def predict_one(bundle, row):
    model = bundle["model"]
    raw_features = bundle["raw_features"]
    frame = pd.DataFrame([row])
    for col in raw_features:
        if col not in frame.columns:
            frame[col] = np.nan if bundle.get("imputation_values") else 0
    frame = frame[raw_features].copy()
    imputation_values = bundle.get("imputation_values", {})
    for col, value in imputation_values.items():
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame[col] = frame[col].replace([np.inf, -np.inf], np.nan).fillna(value)
    categorical = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    numeric = [c for c in frame.columns if c not in categorical]
    frame = pd.get_dummies(frame, columns=categorical, dummy_na=True)
    frame = frame.reindex(columns=bundle["features"], fill_value=0)
    if numeric:
        # scaler was fitted on numeric columns; absent one-hot columns are ignored.
        numeric_present = [c for c in numeric if c in frame.columns]
        if numeric_present:
            frame[numeric_present] = bundle["scaler"].transform(
                frame[numeric_present]
            )
    return float(model.predict(frame)[0])
