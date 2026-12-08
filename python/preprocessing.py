"""Shared, prediction-time transaction features and preprocessing factories."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_NUMERIC = [
    "transaction_amount", "customer_account_age_days",
    "avg_transaction_amount_30d", "transactions_last_24h",
    "failed_attempts_last_24h", "new_device_flag",
    "international_transaction_flag", "location_mismatch_flag"
]
RAW_CATEGORICAL = ["transaction_type", "merchant_category", "payment_channel"]
RAW_COLUMNS = ["transaction_timestamp", *RAW_NUMERIC, *RAW_CATEGORICAL]
NUMERIC_FEATURES = [*RAW_NUMERIC, "amount_ratio", "is_weekend"]
CATEGORICAL_FEATURES = [*RAW_CATEGORICAL, "transaction_hour"]
MODEL_FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
BINARY_COLUMNS = ["new_device_flag", "international_transaction_flag", "location_mismatch_flag"]
COUNT_COLUMNS = ["customer_account_age_days", "transactions_last_24h", "failed_attempts_last_24h"]


def build_features(data):
    """Validate raw inputs and deterministically derive the 14 features."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if not data.columns.is_unique:
        raise ValueError("Duplicate input column names.")
    missing = set(RAW_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    raw = data.loc[:, RAW_COLUMNS].copy()
    if raw.isna().any().any():
        raise ValueError("Missing raw feature values.")
    numeric = raw[RAW_NUMERIC].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric inputs.")
    if (numeric < 0).any().any():
        raise ValueError("Negative numeric inputs.")
    if (numeric["transaction_amount"] <= 0).any():
        raise ValueError("Invalid transaction amount.")
    if (numeric["avg_transaction_amount_30d"] <= 0).any():
        raise ValueError("Historical average must be positive.")
    for column in BINARY_COLUMNS:
        if not numeric[column].isin([0, 1]).all():
            raise ValueError(f"Invalid binary feature: {column}")
    for column in COUNT_COLUMNS:
        if not (numeric[column] % 1 == 0).all():
            raise ValueError(f"Expected whole-number input: {column}")
    timestamps = pd.to_datetime(raw["transaction_timestamp"], errors="raise")
    if timestamps.isna().any():
        raise ValueError("Invalid timestamps.")
    if timestamps.dt.tz is not None:
        raise ValueError("Expected timezone-naive timestamps.")
    features = numeric.copy()
    for column in RAW_CATEGORICAL:
        features[column] = raw[column].astype(str)
        if features[column].str.strip().eq("").any():
            raise ValueError(f"Blank category: {column}")
    features["amount_ratio"] = numeric["transaction_amount"] / numeric["avg_transaction_amount_30d"]
    features["is_weekend"] = timestamps.dt.dayofweek.ge(5).astype(int)
    features["transaction_hour"] = timestamps.dt.hour.astype(int).map(lambda hour: f"{hour:02d}")
    features = features.loc[:, MODEL_FEATURES]
    if not np.isfinite(features[NUMERIC_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite engineered features.")
    return features


def make_preprocessor(model_family):
    """Return a NEW, unfitted feature and encoding pipeline."""
    if model_family not in {"logistic", "xgboost", "isolation"}:
        raise ValueError(f"Unsupported model family: {model_family}")
    numeric_transformer = StandardScaler() if model_family == "logistic" else "passthrough"
    encoder = ColumnTransformer([
        ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)
    ], remainder="drop", verbose_feature_names_out=True)
    return Pipeline([
        ("features", FunctionTransformer(build_features, validate=False)),
        ("encode", encoder)
    ])


def make_model_pipeline(estimator, model_family):
    """Combine unfitted preprocessing and estimator in one serializable pipeline."""
    return Pipeline([*make_preprocessor(model_family).steps, ("model", estimator)])
