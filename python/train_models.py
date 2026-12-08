"""Reusable model training and financial evaluation for Project 13."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
from .preprocessing import make_model_pipeline


def train_logistic(X, y, seed=42):
    """Fit a fresh class-weighted pipeline on training observations only."""
    estimator = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                   max_iter=1000, tol=1e-4, random_state=seed)
    pipeline = make_model_pipeline(estimator, "logistic")
    with threadpool_limits(limits=2):
        pipeline.fit(X, y)
    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Expected class order [0, 1].")
    if np.any(pipeline.named_steps["model"].n_iter_ >= estimator.max_iter):
        raise RuntimeError("Logistic Regression reached its iteration limit.")
    return pipeline


def positive_scores(pipeline, X):
    """Return the positive-class score, not a calibrated fraud probability."""
    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Unexpected classifier class order.")
    return pipeline.predict_proba(X)[:, 1]


def evaluate_scores(y, scores, amounts, threshold=0.5):
    """Evaluate aligned labels, high-risk scores and transaction amounts."""
    if isinstance(y, pd.Series) and isinstance(amounts, pd.Series):
        if not y.index.equals(amounts.index):
            raise ValueError("Labels and amounts are misaligned.")
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    if y.ndim != 1 or y.shape != scores.shape or y.shape != amounts.shape:
        raise ValueError("Expected aligned one-dimensional inputs.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary classes must be present.")
    if not np.isfinite(scores).all() or not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError("Invalid scores or amounts.")
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n = len(y)
    reviewed = tp + fp
    def divide(a, b):
        return float(a / b) if b else 0.0
    precision = divide(tp, reviewed)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    total_fraud_value = float(amounts[y == 1].sum())
    flagged_value = float(amounts[(y == 1) & (pred == 1)].sum())
    missed_value = float(amounts[(y == 1) & (pred == 0)].sum())
    metrics = {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "accuracy": divide(tp + tn, n),
        "precision": precision, "recall": recall,
        "f1": divide(2 * precision * recall, precision + recall),
        "f2": divide(5 * precision * recall, 4 * precision + recall),
        "balanced_accuracy": (recall + specificity) / 2,
        "specificity": specificity, "false_positive_rate": divide(fp, tn + fp),
        "false_negative_rate": divide(fn, tp + fn),
        "review_rate": divide(reviewed, n), "validation_prevalence": divide(tp + fn, n),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "evaluated_transactions": n, "actual_fraud_cases": tp + fn,
        "review_transactions": reviewed, "fraud_value_total": total_fraud_value,
        "fraud_value_flagged": flagged_value, "fraud_value_missed": missed_value,
        "fraud_value_capture_rate": divide(flagged_value, total_fraud_value),
    }
    return metrics, pred


def logistic_coefficients(pipeline):
    """Coefficients in the fitted, transformed feature space."""
    names = pipeline.named_steps["encode"].get_feature_names_out()
    coef = pipeline.named_steps["model"].coef_[0]
    result = pd.DataFrame({"feature": names, "coefficient": coef,
                           "odds_multiplier": np.exp(coef)})
    return result.sort_values("coefficient", ascending=False).reset_index(drop=True)
