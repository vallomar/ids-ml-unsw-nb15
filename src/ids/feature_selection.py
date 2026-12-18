"""Dimensionality reduction by Mutual Information (train-only), with the number
of kept features chosen on a validation split carved from TRAIN."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score

from . import config as C


def mutual_information(X: pd.DataFrame, y: pd.Series, max_rows=40000) -> pd.Series:
    """Non-parametric MI between each feature and the label (k-NN estimator).
    Captures non-linear univariate dependencies without distributional assumptions."""
    rng = np.random.RandomState(C.SEED)
    idx = rng.choice(len(X), size=min(max_rows, len(X)), replace=False)
    discrete = np.array([X[c].nunique() <= 2 for c in X.columns])
    mi = mutual_info_classif(X.iloc[idx].values, y.iloc[idx].values,
                             discrete_features=discrete, random_state=C.SEED, n_neighbors=5)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def choose_k(X_tr, y_tr, X_val, y_val, ranking: pd.Series, ks=(5, 8, 10, 12, 15, 20, 25, 30)):
    """Macro-F1 of a light RF on validation for growing k. Pick the smallest k whose
    score is within 0.5 point of the best (parsimony principle)."""
    ks = [k for k in ks if k < len(ranking)] + [len(ranking)]
    scores = {}
    for k in ks:
        cols = ranking.index[:k]
        rf = RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=C.SEED)
        rf.fit(X_tr[cols], y_tr)
        scores[k] = f1_score(y_val, rf.predict(X_val[cols]), average="macro")
    best = max(scores.values())
    k_star = min(k for k, s in scores.items() if s >= best - 0.005)
    return k_star, scores


def shap_ranking(xgb_model, X: pd.DataFrame, max_rows=5000) -> pd.Series:
    """Mean |SHAP| per feature computed with XGBoost's exact TreeSHAP (pred_contribs).
    Used as an independent cross-check of the MI ranking."""
    import xgboost as xgb
    Xs = X.sample(min(max_rows, len(X)), random_state=C.SEED)
    contrib = xgb_model.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(0), index=X.columns).sort_values(ascending=False)
