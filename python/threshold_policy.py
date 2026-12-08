"""Validation-only threshold sweep; all tied scores stay together."""
import numpy as np
import pandas as pd


def threshold_sweep(y, scores, amounts, capacity, review_cost=50, missed_cost=1000):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if y.ndim != 1 or y.shape != scores.shape or y.shape != amounts.shape:
        raise ValueError('Expected aligned one-dimensional arrays.')
    if set(np.unique(y)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('Both classes and finite scores required.')
    if not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError('Amounts must be finite and positive.')
    if not isinstance(capacity, (int, np.integer)) or not 0 <= capacity <= len(y):
        raise ValueError('Invalid capacity.')
    if not all(np.isfinite(v) and v >= 0 for v in (review_cost, missed_cost)):
        raise ValueError('Costs must be finite and nonnegative.')
    order = np.argsort(-scores, kind='stable')
    s, labels = scores[order], y[order].astype(np.int64)
    paise = np.rint(amounts[order] * 100).astype(np.int64)
    if not np.allclose(paise / 100, amounts[order], rtol=0, atol=1e-8):
        raise ValueError('Expected currency values with at most two decimal places.')
    # A feasible score threshold cannot split an equal-score group.
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    reviewed = np.r_[0, ends + 1]
    threshold = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    tp = np.r_[0, np.cumsum(labels)[ends]]
    flagged_paise = np.r_[0, np.cumsum(paise * labels)[ends]]
    total_paise = int(np.sum(paise * labels))
    positives = int(labels.sum())
    negatives = len(y) - positives
    fp = reviewed - tp
    fn = positives - tp
    tn = negatives - fp
    precision = np.divide(tp, reviewed, out=np.zeros(len(tp), dtype=float), where=reviewed != 0)
    recall = tp / positives
    f1 = np.divide(2 * tp, 2*tp+fp+fn, out=np.zeros(len(tp), dtype=float), where=(2*tp+fp+fn)!=0)
    return pd.DataFrame({
        'threshold': threshold, 'review_transactions': reviewed,
        'review_rate': reviewed/len(y), 'capacity_feasible': reviewed <= capacity,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': precision, 'recall': recall, 'f1': f1,
        'false_positive_rate': fp/negatives,
        'fraud_value_flagged': flagged_paise/100,
        'fraud_value_missed': (total_paise-flagged_paise)/100,
        'fraud_value_capture_rate': flagged_paise/total_paise,
        'review_cost': reviewed*review_cost,
        'missed_fraud_cost': fn*missed_cost,
        'scenario_cost': reviewed*review_cost+fn*missed_cost,
    })


def select_operating_point(sweep):
    """Minimize assumed cost; ties: more captured value, fewer reviews, higher threshold."""
    feasible = sweep.loc[sweep['capacity_feasible']]
    if feasible.empty:
        raise ValueError('No feasible thresholds.')
    return feasible.sort_values(
        ['scenario_cost','fraud_value_flagged','review_transactions','threshold'],
        ascending=[True,False,True,False], kind='stable').iloc[0]
