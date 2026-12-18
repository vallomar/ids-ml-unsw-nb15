"""Train-only fitted preprocessing: categorical encoding, log1p, RobustScaler."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from . import config as C


def split(df: pd.DataFrame):
    """Strict stratified 80/20 split. Stratifying on the attack category (not just
    the binary label) guarantees that rare families (Worms, Shellcode, ...) are
    represented in both subsets with the same proportions."""
    tr, te = train_test_split(df, test_size=C.TEST_SIZE, stratify=df[C.CATEGORY],
                              random_state=C.SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


class Preprocessor:
    """All statistics (category vocabularies, skewness, quantiles) are learnt
    with .fit() on the TRAIN subset only, then applied unchanged to test."""

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        X = df.drop(columns=[C.TARGET, C.CATEGORY])
        self.num_cols = [c for c in X.columns if c not in C.CATEGORICAL_COLS]
        self.vocab = {c: X[c].value_counts().index[:C.TOP_K_CATEGORIES[c]].tolist()
                      for c in C.CATEGORICAL_COLS}
        # heavy-tailed non-negative features -> log1p (decided on train skewness)
        sk = X[self.num_cols].skew()
        self.log_cols = [c for c in self.num_cols
                         if sk[c] > 1.0 and (X[c] >= 0).all() and X[c].nunique() > 2]
        Xn = self._numeric(X)
        self.scaler = RobustScaler(quantile_range=(5.0, 95.0)).fit(Xn)
        self.feature_names = list(Xn.columns) + self._cat_names()
        return self

    def _numeric(self, X):
        Xn = X[self.num_cols].astype("float64").copy()
        Xn[self.log_cols] = np.log1p(Xn[self.log_cols].clip(lower=0))
        return Xn

    def _cat_names(self):
        return [f"{c}={v}" for c in C.CATEGORICAL_COLS for v in self.vocab[c] + ["other"]]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.drop(columns=[C.TARGET, C.CATEGORY], errors="ignore")
        Xn = pd.DataFrame(self.scaler.transform(self._numeric(X)),
                          columns=self.num_cols, index=X.index)
        # clip extreme scaled values so a single huge flow cannot saturate the LSTM
        Xn = Xn.clip(-10, 10)
        cats = []
        for c in C.CATEGORICAL_COLS:
            v = X[c].where(X[c].isin(self.vocab[c]), "other")
            cats.append(pd.get_dummies(v).reindex(columns=self.vocab[c] + ["other"],
                                                  fill_value=0)
                        .add_prefix(f"{c}=").astype("float64"))
        out = pd.concat([Xn] + cats, axis=1)
        out.columns = self.feature_names
        return out.astype("float32")
