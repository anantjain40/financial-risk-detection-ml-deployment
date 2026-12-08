"""Project 13: unsupervised anomaly detection and capacity diagnostics."""
import numpy as np
from sklearn.ensemble import IsolationForest
from .preprocessing import RAW_COLUMNS, make_model_pipeline


def train_isolation(X, seed=42):
    """Fit on raw training predictors only, without target labels."""
    if list(X.columns) != RAW_COLUMNS:
        raise ValueError("Expected the exact raw predictor schema.")
    estimator = IsolationForest(n_estimators=150, max_samples=256,
        contamination="auto", max_features=1.0, bootstrap=False,
        random_state=seed, n_jobs=2)
    pipeline = make_model_pipeline(estimator, "isolation")
    pipeline.fit(X)
    return pipeline


def anomaly_scores(pipeline, X):
    """Higher scores indicate greater unusualness, not fraud probability."""
    return -np.asarray(pipeline.score_samples(X), dtype=float)


def capacity_threshold(scores, capacity):
    """Largest feasible review group using a >= threshold, no split ties.

    Uses scores only, never labels. The result is a validation diagnostic,
    not a guaranteed future workload or final operational threshold.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty finite score vector.")
    if not isinstance(capacity, (int, np.integer)) or not 0 <= capacity <= len(scores):
        raise ValueError("Invalid review capacity.")
    values, counts = np.unique(scores, return_counts=True)
    cumulative = np.cumsum(counts[::-1])
    feasible = np.flatnonzero(cumulative <= capacity)
    if not feasible.size:
        return float(np.nextafter(values[-1], np.inf))
    return float(values[::-1][feasible[-1]])
