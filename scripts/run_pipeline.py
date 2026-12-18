"""End-to-end IDS pipeline (UNSW-NB15).

    python scripts/run_pipeline.py

Steps: audit -> leakage control & dedup -> stratified 80/20 split -> train-only
preprocessing -> Mutual-Information selection (k chosen on validation) ->
LSTM / Random Forest / XGBoost on full and reduced feature sets -> security
metrics, per-family detection, latency, SOC cost analysis. All figures go to
reports/figures and all numbers to reports/results.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids import config as C, data, preprocessing as P, feature_selection as FS  # noqa: E402
from ids import models as M, evaluation as E, plots  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(C.SEED)

    # ------------------------------------------------------------------ 1. Audit
    raw = data.load_raw()
    log(f"Loaded {raw.shape}")
    audit = data.audit(raw)
    data.dictionary_table(raw).to_csv(C.RES_DIR / "data_dictionary.csv", index=False)
    plots.leakage_probes(audit["leakage_probe_acc"], audit["majority_baseline_acc"])
    log(f"Audit: {audit['exact_duplicates']} exact dups, probes={audit['leakage_probe_acc']}")

    # --------------------------------------------------- 2. Leakage control + dedup
    df, clean_log = data.clean(raw)
    plots.class_distribution(audit["category_counts"], clean_log["category_counts_out"])
    data.outlier_report(df).to_csv(C.RES_DIR / "outliers.csv", index=False)
    log(f"Clean: {clean_log['rows_in']} -> {clean_log['rows_out']} rows")

    # ------------------------------------------------------------ 3. Split + prep
    train, test = P.split(df)
    pre = P.Preprocessor().fit(train)
    X_train, X_test = pre.transform(train), pre.transform(test)
    y_train, y_test = train[C.TARGET].values, test[C.TARGET].values
    plots.skew_before_after(train, ["sbytes", "dur", "sload", "smean", "ct_srv_src"], X_train)
    # validation carved from TRAIN only (k choice + LSTM early stopping)
    Xtr_s, Xval, ytr_s, yval = train_test_split(X_train, y_train, test_size=C.VAL_SIZE,
                                                stratify=train[C.CATEGORY], random_state=C.SEED)
    split_info = dict(train=len(train), test=len(test), train_sub=len(Xtr_s), val=len(Xval),
                      n_features_encoded=X_train.shape[1], log1p_cols=pre.log_cols,
                      train_attack_ratio=float(y_train.mean()), test_attack_ratio=float(y_test.mean()),
                      train_cat=train[C.CATEGORY].value_counts().to_dict(),
                      test_cat=test[C.CATEGORY].value_counts().to_dict())
    log(f"Split: {split_info['train']} / {split_info['test']}, {X_train.shape[1]} encoded features")

    # ------------------------------------------------------- 4. Feature selection
    t0 = time.perf_counter()
    mi = FS.mutual_information(X_train, pd.Series(y_train))
    k_star, k_scores = FS.choose_k(Xtr_s, ytr_s, Xval, yval, mi)
    selected = list(mi.index[:k_star])
    sel_time = time.perf_counter() - t0
    mi.to_csv(C.RES_DIR / "mutual_information.csv", header=["mi"])
    plots.mi_ranking(mi, k_star); plots.k_curve(k_scores, k_star)
    log(f"MI selection: k*={k_star} -> {selected}")

    feature_sets = {"complet": list(X_train.columns), "réduit": selected}
    rows, cms, probas, histories, fitted = [], {}, {}, {}, {}

    # ------------------------------------------------------------- 5. Modelling
    for fs_name, cols in feature_sets.items():
        for name in ["Random Forest", "XGBoost", "LSTM"]:
            log(f"Training {name} on {fs_name} ({len(cols)} features)")
            t0 = time.perf_counter()
            if name == "Random Forest":
                model = M.build_rf().fit(X_train[cols], y_train)
            elif name == "XGBoost":
                model = M.build_xgb(y_train).fit(X_train[cols], y_train)
            else:
                model = M.LSTMClassifier().fit(Xtr_s[cols].values, ytr_s, Xval[cols].values, yval)
                histories[fs_name] = model.history
            train_time = time.perf_counter() - t0
            Xin = X_test[cols] if name != "LSTM" else X_test[cols].values
            proba, inf_time = E.timed_proba(model, Xin)
            m = E.metrics(y_test, proba)
            m.update(model=name, features=fs_name, n_features=len(cols), train_time_s=train_time,
                     inference_time_s=inf_time, latency_us=inf_time / len(X_test) * 1e6,
                     size_kb=E.model_size_kb(model),
                     single_flow_ms=E.single_flow_latency_ms(model, X_test[cols].values),
                     epochs=len(model.history["loss"]) if name == "LSTM" else None)
            rows.append(m)
            cms[f"{name}\n({fs_name}, {len(cols)} attr.)"] = m
            probas[(name, fs_name)] = proba
            fitted[(name, fs_name)] = model
            log(f"  F1-macro={m['f1_macro']:.4f} recall_att={m['recall_attack']:.4f} "
                f"FP={m['FP']} FN={m['FN']} t_train={train_time:.1f}s lat={m['latency_us']:.1f}us")

    table = pd.DataFrame(rows)
    table.to_csv(C.RES_DIR / "model_comparison.csv", index=False)

    # ------------------------------------------------------------ 6. Analysis
    shap = FS.shap_ranking(fitted[("XGBoost", "complet")], X_test)
    shap.to_csv(C.RES_DIR / "shap_ranking.csv", header=["mean_abs_shap"])
    plots.mi_vs_shap(mi, shap, k_star)
    overlap = len(set(mi.index[:k_star]) & set(shap.index[:k_star]))

    plots.lstm_history(histories["réduit"], "07_lstm_training.png")
    plots.confusion_grid({k: v for k, v in cms.items() if "réduit" in k})
    plots.confusion_grid({k: v for k, v in cms.items() if "complet" in k}, "08b_confusion_full.png")
    plots.comparison_bars(table)
    percat = pd.DataFrame({m: E.per_category_detection(test[C.CATEGORY], y_test, probas[(m, "réduit")])
                           for m in ["LSTM", "Random Forest", "XGBoost"]})
    percat = percat.iloc[np.argsort([-split_info["test_cat"][c] for c in percat.index])]
    percat.to_csv(C.RES_DIR / "per_category_detection.csv")
    plots.per_category(percat)
    plots.roc_pr({m: (y_test, probas[(m, "réduit")]) for m in ["LSTM", "Random Forest", "XGBoost"]})
    costs = {m: E.cost_curve(y_test, probas[(m, "réduit")]) for m in ["LSTM", "Random Forest", "XGBoost"]}
    plots.cost_curves(costs)
    cost_summary = {}
    for m, cdf in costs.items():
        default = cdf.iloc[(cdf.threshold - 0.5).abs().argmin()]
        best = cdf.loc[cdf.cost.idxmin()]
        cost_summary[m] = dict(default_thr=0.5, default_FN=int(default.FN), default_FP=int(default.FP),
                               default_cost=float(default.cost), best_thr=float(best.threshold),
                               best_FN=int(best.FN), best_FP=int(best.FP), best_cost=float(best.cost))

    summary = dict(audit=audit, cleaning=clean_log, split=split_info,
                   selection=dict(method="mutual_information", k_star=k_star, k_scores=k_scores,
                                  selected=selected, time_s=sel_time,
                                  shap_top=list(shap.index[:k_star]), mi_shap_overlap=overlap),
                   cost=cost_summary,
                   lstm_params=M.LSTMClassifier().p,
                   lstm_n_params={fs: fitted[("LSTM", fs)].count_params() for fs in feature_sets})
    (C.RES_DIR / "summary.json").write_text(json.dumps(to_builtin(summary), indent=2, ensure_ascii=False))
    log("Done. Results in reports/results, figures in reports/figures")
    print(table[["model", "features", "n_features", "f1_macro", "recall_attack", "precision_attack",
                 "FP", "FN", "train_time_s", "latency_us", "single_flow_ms", "size_kb"]].to_string())


if __name__ == "__main__":
    main()
