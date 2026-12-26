"""Metrics, threshold choice and latency. Positive class = 1 (flagged)."""
import statistics
import time

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def metrics_at(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=np.nan
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ap = average_precision_score(y_true, scores) if len(set(y_true.tolist())) == 2 else float("nan")
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "precision": float(p[0]),
        "recall": float(r[0]),
        "f1": float(f[0]),
        "average_precision": float(ap),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def choose_threshold(y_true, scores):
    """Validation only. Maximize F1; tie-break: the higher threshold (fewer false positives)."""
    best = None
    for t in sorted(set(float(s) for s in scores)):
        m = metrics_at(y_true, scores, t)
        f1 = 0.0 if np.isnan(m["f1"]) else m["f1"]
        if best is None or f1 > best[0] or (f1 == best[0] and t > best[1]):
            best = (f1, t)
    return best[1]


def latency_ms(predict_one, texts, warmup=20, repeats=3):
    """Median and p95 milliseconds per single text, preprocessing included."""
    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for _ in range(repeats):
        for t in texts:
            start = time.perf_counter()
            predict_one(t)
            times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "p95_ms": times[int(0.95 * (len(times) - 1))],
        "runs": len(times),
    }
