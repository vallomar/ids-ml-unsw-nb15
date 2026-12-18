"""Security-oriented evaluation: confusion matrix, per-class P/R/F1, macro/weighted
F1, ROC/PR-AUC, inference latency, per-attack-family detection rate, cost curve."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, accuracy_score)

from . import config as C


def timed_proba(model, X, repeats=3):
    """Best-of-N wall time to score the whole matrix -> per-flow latency (µs)."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        proba = model.predict_proba(X)[:, 1]
        best = min(best, time.perf_counter() - t0)
    return proba, best


def metrics(y_true, proba, thr=0.5) -> dict:
    y_pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return dict(
        TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn),
        accuracy=accuracy_score(y_true, y_pred),
        precision_normal=p[0], recall_normal=r[0], f1_normal=f[0],
        precision_attack=p[1], recall_attack=r[1], f1_attack=f[1],
        f1_macro=f1_score(y_true, y_pred, average="macro"),
        f1_weighted=f1_score(y_true, y_pred, average="weighted"),
        roc_auc=roc_auc_score(y_true, proba),
        pr_auc=average_precision_score(y_true, proba),
        false_alarm_rate=fp / (fp + tn), miss_rate=fn / (fn + tp),
    )


def per_category_detection(categories, y_true, proba, thr=0.5) -> pd.Series:
    """Recall per attack family (and specificity for 'Normal')."""
    pred = (proba >= thr).astype(int)
    df = pd.DataFrame(dict(cat=np.asarray(categories), y=np.asarray(y_true), pred=pred))
    return df.groupby("cat").apply(lambda g: (g.pred == g.y).mean(), include_groups=False)


def cost_curve(y_true, proba, thresholds=np.linspace(0.01, 0.99, 99)):
    y = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba >= t
        fn = int(((~pred) & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        rows.append(dict(threshold=t, FN=fn, FP=fp, cost=C.COST_FN * fn + C.COST_FP * fp))
    return pd.DataFrame(rows)


def model_size_kb(model) -> float:
    if hasattr(model, "model"):            # Keras wrapper
        return model.count_params() * 4 / 1024
    return len(pickle.dumps(model)) / 1024


def single_flow_latency_ms(model, X, n=200) -> float:
    """Median latency (ms) to score ONE flow at a time, i.e. the streaming setting
    of a real-time IDS sensor (no batching). Tree ensembles use a single thread."""
    X = np.asarray(X, dtype="float32")
    rng = np.random.RandomState(C.SEED)
    rows = X[rng.choice(len(X), n, replace=False)]
    times = []
    if hasattr(model, "model"):                       # Keras LSTM: direct graph call
        from .models import to_sequences
        net, ts = model.model, model.p["timesteps"]
        net(to_sequences(rows[:1], ts), training=False)  # warm-up
        for r in rows:
            t0 = time.perf_counter(); net(to_sequences(r[None], ts), training=False)
            times.append(time.perf_counter() - t0)
    else:
        old = getattr(model, "n_jobs", None)
        if old is not None:
            model.set_params(n_jobs=1)
        model.predict_proba(rows[:1])
        for r in rows:
            t0 = time.perf_counter(); model.predict_proba(r[None])
            times.append(time.perf_counter() - t0)
        if old is not None:
            model.set_params(n_jobs=old)
    return float(np.median(times) * 1e3)
