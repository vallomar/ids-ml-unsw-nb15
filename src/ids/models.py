"""Model zoo: sequential LSTM (mandatory) and tabular references (RF, XGBoost)."""
from __future__ import annotations

import os
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from . import config as C


def build_rf():
    return RandomForestClassifier(**C.RF_PARAMS)


def build_xgb(y_train):
    pos = float(np.mean(y_train))
    return XGBClassifier(scale_pos_weight=(1 - pos) / pos, **C.XGB_PARAMS)


def to_sequences(X, timesteps=1):
    """Reshape a 2-D matrix (n, f) into the 3-D tensor (n, timesteps, f // timesteps)
    expected by Keras recurrent layers."""
    X = np.asarray(X, dtype="float32")
    n, f = X.shape
    assert f % timesteps == 0, "features must be divisible by timesteps"
    return X.reshape(n, timesteps, f // timesteps)


class LSTMClassifier:
    """Stacked LSTM: LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(32) -> sigmoid.
    Loss: binary cross-entropy with class weights; optimiser: Adam; early stopping
    on a validation split taken from the training data only."""

    def __init__(self, **kw):
        self.p = {**C.LSTM_PARAMS, **kw}
        self.history = None

    def _build(self, n_feat):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(C.SEED)
        p = self.p
        m = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(p["timesteps"], n_feat // p["timesteps"])),
            tf.keras.layers.LSTM(p["units"][0], return_sequences=True),
            tf.keras.layers.Dropout(p["dropout"]),
            tf.keras.layers.LSTM(p["units"][1]),
            tf.keras.layers.Dropout(p["dropout"]),
            tf.keras.layers.Dense(p["dense"], activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        m.compile(optimizer=tf.keras.optimizers.Adam(p["lr"]), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
        return m

    def fit(self, X, y, X_val, y_val):
        import tensorflow as tf
        y = np.asarray(y)
        self.model = self._build(X.shape[1])
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.p["patience"],
                                              restore_best_weights=True)
        self.history = self.model.fit(
            to_sequences(X, self.p["timesteps"]), y,
            validation_data=(to_sequences(X_val, self.p["timesteps"]), np.asarray(y_val)),
            epochs=self.p["epochs"], batch_size=self.p["batch_size"],
            class_weight={0: cw[0], 1: cw[1]}, callbacks=[es], verbose=0).history
        return self

    def predict_proba(self, X):
        p = self.model.predict(to_sequences(X, self.p["timesteps"]),
                               batch_size=4096, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def count_params(self):
        return int(self.model.count_params())
