"""Figures used in the report (saved as PNG, 150 dpi)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

BLUE, ORANGE, GREEN, GREY, RED = "#2563eb", "#ea580c", "#16a34a", "#6b7280", "#dc2626"
MODEL_COLORS = {"LSTM": BLUE, "Random Forest": GREEN, "XGBoost": ORANGE}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 150})


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def class_distribution(before: dict, after: dict):
    cats = sorted(before, key=lambda k: -before[k])
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(x - .2, [before[c] for c in cats], .4, label="Brut", color=GREY)
    ax.bar(x + .2, [after.get(c, 0) for c in cats], .4, label="Après nettoyage", color=BLUE)
    ax.set_yscale("log"); ax.set_xticks(x, cats, rotation=30, ha="right")
    ax.set_ylabel("Nombre de flux (log)"); ax.set_title("Distribution des catégories de trafic")
    ax.legend(frameon=False)
    _save(fig, "01_class_distribution.png")


def leakage_probes(probes: dict, majority: float):
    names = list(probes)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(names, [probes[n] * 100 for n in names], color=RED)
    ax.axvline(majority * 100, color=GREY, ls="--", label=f"Classe majoritaire ({majority*100:.1f}%)")
    for i, n in enumerate(names):
        ax.text(probes[n] * 100 + .5, i, f"{probes[n]*100:.1f}%", va="center")
    ax.set_xlim(50, 105); ax.set_xlabel("Exactitude CV avec UN SEUL attribut (%)")
    ax.set_title("Sondes de fuite : attributs contextuels")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    _save(fig, "02_leakage_probes.png")


def skew_before_after(raw: pd.DataFrame, feats, scaled: pd.DataFrame):
    fig, axes = plt.subplots(2, len(feats), figsize=(2.2 * len(feats), 3.6))
    for j, f in enumerate(feats):
        axes[0, j].hist(raw[f], bins=50, color=GREY); axes[0, j].set_title(f, fontsize=8)
        axes[1, j].hist(scaled[f], bins=50, color=BLUE)
        axes[0, j].set_yscale("log"); axes[1, j].set_yscale("log")
    axes[0, 0].set_ylabel("Brut"); axes[1, 0].set_ylabel("log1p + Robust")
    fig.suptitle("Dispersion des flux : avant / après transformation", fontweight="bold")
    _save(fig, "03_scaling.png")


def mi_ranking(mi: pd.Series, k: int):
    top = mi.head(30)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = [BLUE if i >= len(top) - k else GREY for i in range(len(top))]
    ax.barh(top.index, top.values, color=colors)
    ax.set_xlabel("Information mutuelle (nats)")
    ax.set_title(f"Classement IM — {k} attributs retenus (bleu)")
    _save(fig, "04_mutual_information.png")


def k_curve(scores: dict, k_star: int):
    ks = sorted(scores)
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.plot(ks, [scores[k] * 100 for k in ks], "o-", color=BLUE)
    ax.axvline(k_star, color=ORANGE, ls="--", label=f"k* = {k_star}")
    ax.set_xlabel("Nombre d'attributs (top-k IM)"); ax.set_ylabel("F1 macro validation (%)")
    ax.set_title("Choix de k sur la validation (train uniquement)"); ax.legend(frameon=False)
    _save(fig, "05_k_selection.png")


def mi_vs_shap(mi: pd.Series, shap: pd.Series, k: int):
    feats = list(dict.fromkeys(list(mi.index[:k]) + list(shap.index[:k])))
    df = pd.DataFrame({"IM": mi.reindex(feats) / mi.max(), "SHAP": shap.reindex(feats) / shap.max()})
    df = df.sort_values("SHAP")
    fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(df) + 1.2))
    y = np.arange(len(df))
    ax.barh(y - .2, df["IM"], .4, color=BLUE, label="IM (normalisée)")
    ax.barh(y + .2, df["SHAP"], .4, color=ORANGE, label="|SHAP| moyen (normalisé)")
    ax.set_yticks(y, df.index); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Validation croisée du classement : IM vs SHAP")
    _save(fig, "06_mi_vs_shap.png")


def lstm_history(hist: dict, name):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    ax[0].plot(hist["loss"], label="train", color=BLUE); ax[0].plot(hist["val_loss"], label="validation", color=ORANGE)
    ax[0].set_title("Perte (BCE pondérée)"); ax[0].set_xlabel("Époque"); ax[0].legend(frameon=False)
    ax[1].plot(hist["auc"], color=BLUE); ax[1].plot(hist["val_auc"], color=ORANGE)
    ax[1].set_title("ROC-AUC"); ax[1].set_xlabel("Époque")
    _save(fig, name)


def confusion_grid(results: dict, name="08_confusion_matrices.png"):
    keys = list(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.7))
    for ax, k in zip(np.atleast_1d(axes), keys):
        r = results[k]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / cm[i].sum() * 100
                ax.text(j, i, f"{cm[i, j]:,}\n{pct:.1f}%".replace(",", " "), ha="center", va="center",
                        color="white" if pct > 60 else "black", fontsize=8)
        ax.set_xticks([0, 1], ["Normal", "Attaque"]); ax.set_yticks([0, 1], ["Normal", "Attaque"])
        ax.set_xlabel("Prédit"); ax.set_title(k, fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("Réel")
    _save(fig, name)


def comparison_bars(table: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
    for ax, (col, lab) in zip(axes, [("f1_macro", "F1 macro (%)"), ("recall_attack", "Rappel attaque (%)"),
                                     ("single_flow_ms", "Latence flux unitaire (ms)")]):
        models = table["model"].unique(); x = np.arange(len(models))
        for i, fs in enumerate(["complet", "réduit"]):
            sub = table[table.features == fs].set_index("model").reindex(models)
            v = sub[col] * (100 if col != "single_flow_ms" else 1)
            ax.bar(x + (i - .5) * .38, v, .38, label=f"Jeu {fs}", color=[GREY, BLUE][i])
            for xi, vi in zip(x, v):
                ax.text(xi + (i - .5) * .38, vi, f"{vi:.1f}" if col != "single_flow_ms" else f"{vi:.2f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, models, fontsize=8); ax.set_title(lab)
        if col != "single_flow_ms":
            ax.set_ylim(80, 101)
        else:
            ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    _save(fig, "09_comparison.png")


def per_category(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 3))
    cats = df.index.tolist(); x = np.arange(len(cats)); w = .8 / df.shape[1]
    for i, m in enumerate(df.columns):
        ax.bar(x + (i - (df.shape[1] - 1) / 2) * w, df[m] * 100, w, label=m,
               color=MODEL_COLORS.get(m, GREY))
    ax.set_xticks(x, cats, rotation=30, ha="right"); ax.set_ylim(0, 105)
    ax.set_ylabel("Taux de détection (%)")
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("Détection par famille d'attaque (jeu réduit, test)")
    _save(fig, "10_per_category.png")


def roc_pr(curves: dict):
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3))
    for m, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=m, color=MODEL_COLORS.get(m)); ax[1].plot(rc, pr, label=m, color=MODEL_COLORS.get(m))
    ax[0].plot([0, 1], [0, 1], ls=":", color=GREY)
    ax[0].set_xlabel("Taux de faux positifs"); ax[0].set_ylabel("Taux de vrais positifs"); ax[0].set_title("Courbe ROC")
    ax[1].set_xlabel("Rappel"); ax[1].set_ylabel("Précision"); ax[1].set_title("Courbe Précision-Rappel")
    ax[0].set_xscale("log"); ax[0].set_xlim(1e-3, 1); ax[1].legend(frameon=False)
    _save(fig, "11_roc_pr.png")


def cost_curves(curves: dict):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for m, df in curves.items():
        c = MODEL_COLORS.get(m)
        ax[0].plot(df.threshold, df.cost, color=c, label=m)
        best = df.loc[df.cost.idxmin()]
        ax[0].scatter([best.threshold], [best.cost], color=c, zorder=3)
        ax[1].plot(df.threshold, df.FN, color=c, label=f"{m} FN")
        ax[1].plot(df.threshold, df.FP, color=c, ls="--", label=f"{m} FP")
    ax[0].set_xlabel("Seuil de décision"); ax[0].set_ylabel(f"Coût = {C.COST_FN:.0f}·FN + {C.COST_FP:.0f}·FP")
    ax[0].set_title("Coût opérationnel SOC"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_yscale("log")
    ax[1].set_xlabel("Seuil de décision"); ax[1].set_ylabel("Nombre d'erreurs"); ax[1].set_yscale("log")
    ax[1].set_title("Arbitrage FN (trait plein) / FP (tirets)")
    _save(fig, "12_cost_threshold.png")
