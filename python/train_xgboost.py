"""Project 13: controlled CPU XGBoost candidates, training partition only."""
import numpy as np
from xgboost import XGBClassifier
from .preprocessing import make_model_pipeline


def train_xgboost(X, y, positive_weight, seed=42):
    """Fit a new pipeline; the caller supplies a training-derived class weight."""
    if not X.index.equals(y.index) or set(y.unique()) != {0, 1}:
        raise ValueError("Expected aligned training inputs and both binary classes.")
    if not np.isfinite(positive_weight) or positive_weight <= 0:
        raise ValueError("Positive-class weight must be finite and positive.")
    estimator = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", device="cpu", n_jobs=2,
        n_estimators=150, max_depth=3, learning_rate=0.05,
        min_child_weight=5, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=2.0, reg_alpha=0.0,
        scale_pos_weight=float(positive_weight), random_state=seed,
    )
    pipeline = make_model_pipeline(estimator, "xgboost")
    pipeline.fit(X, y)
    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Unexpected class order.")
    return pipeline
