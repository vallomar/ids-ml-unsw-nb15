"""Sanity tests for the leakage guarantees of the pipeline (synthetic data, fast)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ids import config as C, data, preprocessing as P  # noqa: E402
from ids.models import to_sequences  # noqa: E402


def make_df(n=400, seed=0):
    rng = np.random.RandomState(seed)
    cats = rng.choice(["Normal", "DoS", "Exploits", "Worms"], n, p=[.5, .2, .25, .05])
    return pd.DataFrame({
        "id": np.arange(n), "srcip": "10.0.0.1", "sttl": rng.choice([31, 254], n),
        "stcpb": rng.randint(0, 2**31, n), "dur": rng.exponential(1, n),
        "sbytes": rng.lognormal(6, 2, n).round(), "proto": rng.choice(["tcp", "udp", "icmp"], n),
        "service": rng.choice(["-", "http", "dns"], n), "state": rng.choice(["FIN", "INT"], n),
        "attack_cat": cats, "label": (cats != "Normal").astype(int),
    })


def test_identifiers_and_artefacts_removed():
    df, log = data.clean(make_df())
    for col in ["id", "srcip", "sttl", "stcpb"]:
        assert col not in df.columns
    assert set(log["dropped_columns"]) == {"id", "srcip", "sttl", "stcpb"}


def test_duplicates_removed():
    raw = make_df()
    raw = pd.concat([raw, raw.assign(id=raw.id + 10_000)])  # exact copies with new ids
    df, log = data.clean(raw)
    feats = [c for c in df.columns if c not in (C.TARGET, C.CATEGORY)]
    assert not df.duplicated(subset=feats).any()
    assert log["exact_duplicates_removed"] >= len(raw) // 2


def test_split_is_stratified_and_disjoint():
    df, _ = data.clean(make_df(2000))
    tr, te = P.split(df)
    assert abs(len(te) / len(df) - C.TEST_SIZE) < 0.01
    p_tr = tr[C.CATEGORY].value_counts(normalize=True)
    p_te = te[C.CATEGORY].value_counts(normalize=True)
    assert (p_tr - p_te).abs().max() < 0.02
    feats = [c for c in df.columns if c not in (C.TARGET, C.CATEGORY)]
    assert len(tr.merge(te, on=feats)) == 0           # no flow in both subsets


def test_preprocessor_fitted_on_train_only():
    df, _ = data.clean(make_df(2000))
    tr, te = P.split(df)
    pre = P.Preprocessor().fit(tr)
    center_before = pre.scaler.center_.copy()
    Xte = pre.transform(te)                             # transform must not refit
    assert np.allclose(center_before, pre.scaler.center_)
    assert list(Xte.columns) == pre.feature_names
    assert np.isfinite(Xte.values).all()


def test_lstm_tensor_shape():
    X = np.zeros((7, 12))
    assert to_sequences(X, 1).shape == (7, 1, 12)
    assert to_sequences(X, 3).shape == (7, 3, 4)
