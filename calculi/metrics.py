"""
calculi/metrics.py
~~~~~~~~~~~~~~~~~~~
Regression & classification metrics.
"""
import math


# ── helpers ──────────────────────────────────────────────────────────────
def _mean(arr):
    return sum(arr) / len(arr) if arr else 0.0


def _zip_eq(a, b):
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} vs {len(b)}")
    return zip(a, b)


# ── Regression ──────────────────────────────────────────────────────────
def mse(y_true, y_pred):
    return sum((t - p) ** 2 for t, p in _zip_eq(y_true, y_pred)) / len(y_true)


def rmse(y_true, y_pred):
    return math.sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    return sum(abs(t - p) for t, p in _zip_eq(y_true, y_pred)) / len(y_true)


def r2(y_true, y_pred):
    mean_t = _mean(y_true)
    ss_tot = sum((t - mean_t) ** 2 for t in y_true)
    ss_res = sum((t - p) ** 2 for t, p in _zip_eq(y_true, y_pred))
    if ss_tot == 0:
        return 1.0
    return 1.0 - ss_res / ss_tot


def mape(y_true, y_pred):
    return sum(abs((t - p) / (t if t != 0 else 1e-10)) for t, p in _zip_eq(y_true, y_pred)) / len(y_true) * 100


# ── Classification ──────────────────────────────────────────────────────
def accuracy(y_true, y_pred):
    return sum(1 for t, p in _zip_eq(y_true, y_pred) if t == p) / len(y_true)


def precision(y_true, y_pred):
    tp = sum(1 for t, p in _zip_eq(y_true, y_pred) if t == p == 1)
    fp = sum(1 for t, p in _zip_eq(y_true, y_pred) if t == 0 and p == 1)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    tp = sum(1 for t, p in _zip_eq(y_true, y_pred) if t == p == 1)
    fn = sum(1 for t, p in _zip_eq(y_true, y_pred) if t == 1 and p == 0)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def confusion_matrix(y_true, y_pred, classes=None):
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))
    n = len(classes)
    mat = [[0] * n for _ in range(n)]
    idx = {c: i for i, c in enumerate(classes)}
    for t, p in _zip_eq(y_true, y_pred):
        if t in idx and p in idx:
            mat[idx[t]][idx[p]] += 1
    return mat, classes


def log_loss(y_true, y_prob, eps=1e-15):
    t = [max(eps, min(1 - eps, p)) for p in y_prob]
    return -sum(
        (y * math.log(p) + (1 - y) * math.log(1 - p))
        for y, p in _zip_eq(y_true, t)
    ) / len(y_true)


def roc_auc(y_true, y_score):
    pairs = sorted(zip(y_score, y_true), reverse=True)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = fp = 0
    prev_score = None
    auc = 0.0
    for score, label in pairs:
        if prev_score is not None and score != prev_score:
            auc += (fp + prev_fp) / 2 * (tp - prev_tp) / (n_pos * n_neg)
        prev_fp = fp
        prev_tp = tp
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score
    return auc
