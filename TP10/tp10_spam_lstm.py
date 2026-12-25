# %% [markdown]
# # TP10 – Classification de courriels indésirables par réseau LSTM
#
# **Module :** IA et Cybersécurité · Master MLDS, FST, Université de Nouakchott
# **Étudiant :** Omar Med Vall · **Matricule :** C22452
#
# On entraîne un LSTM multicouche (PyTorch) sur des données **tabulaires** (57 attributs numériques par courriel),
# puis on le compare à un classifieur tabulaire standard, le Random Forest.
# Le notebook suit les cinq étapes de l'énoncé, dans l'ordre.

# %%
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
BLEU, ORANGE, GRIS = "#2a6fb0", "#d9722b", "#6b7280"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})

# %% [markdown]
# ## Étape 1 – Chargement et audit des attributs numériques
# ### 1.1 Chargement du fichier ARFF

# %%
data, meta = arff.loadarff("data/emailspam_numeric.txt")
noms = meta.names()[:-1]
print("Courriels :", len(data), "| Attributs :", len(noms), "| Cible :", meta.names()[-1], meta[meta.names()[-1]])

# %% [markdown]
# ### 1.2 Conversion en `float32` et séparation X / y

# %%
raw_array = np.array(data.tolist(), dtype=np.float32)
X = raw_array[:, :-1]                    # 57 attributs
y = raw_array[:, -1].astype(np.int64)    # classe (0 ou 1)

print("X :", X.shape, X.dtype, "| y :", y.shape, np.unique(y))
for c, n in zip(["Non-Spam (0)", "Spam (1)"], np.bincount(y)):
    print(f"{c:<13}: {n} ({n / len(y):.1%})")

# %% [markdown]
# ### 1.3 Valeurs manquantes et ordres de grandeur

# %%
df = pd.DataFrame(X, columns=noms)
n_doublons = int(pd.DataFrame(raw_array).duplicated().sum())
print("Valeurs manquantes :", int(np.isnan(X).sum()), "| infinies :", int(np.isinf(X).sum()))
print("Lignes en double   :", n_doublons)

groupes = {"word_freq (48, en %)": noms[:48], "char_freq (6, en %)": noms[48:54],
           "capital_run_length (3)": noms[54:]}
audit = pd.DataFrame({g: {"min": df[c].to_numpy().min(), "moyenne": df[c].to_numpy().mean(),
                          "max": df[c].to_numpy().max(), "% de zéros": 100 * (df[c].to_numpy() == 0).mean()}
                      for g, c in groupes.items()}).T
print(audit.round(2).to_string())
print()
print(df[noms[54:]].describe().loc[["min", "50%", "mean", "std", "max"]].round(2).to_string())

# %%
maxi = df.max().to_numpy()
couleurs = [BLEU] * 48 + [GRIS] * 6 + [ORANGE] * 3
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(range(57), maxi, color=couleurs)
ax.set_yscale("log")
ax.set(title="Valeur maximale de chaque attribut (échelle logarithmique)", xlabel="Indice de l'attribut", ylabel="Maximum")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLEU, GRIS, ORANGE)],
          labels=["Fréquence de mots (%)", "Fréquence de caractères (%)", "Séquences de majuscules"], frameon=False)
fig.tight_layout()
fig.savefig(FIG / "01_ordres_de_grandeur.png")
plt.show()

# %% [markdown]
# **Lecture de l'audit.** Aucune valeur manquante. Les classes sont modérément déséquilibrées (60,6 % / 39,4 %), d'où
# l'intérêt du F1 et de la PR-AUC à côté de l'accuracy. Les échelles sont très hétérogènes : les fréquences de mots
# plafonnent à 42,81 %, alors que la longueur totale de majuscules atteint 15 841. Sans normalisation, les trois dernières
# colonnes satureraient les portes du LSTM (sigmoïde et tanh). Enfin, plus de 80 % des fréquences de mots valent zéro.

# %% [markdown]
# ## Étape 2 – Partitionnement et standardisation
# Découpage stratifié 80/20, puis `StandardScaler` ajusté **uniquement** sur l'entraînement.

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # moyenne et écart-type appris sur le train seulement
X_test_scaled = scaler.transform(X_test)         # simple application au test : pas de fuite de données

print("Train :", X_train.shape, f"| spam {y_train.mean():.2%}")
print("Test  :", X_test.shape, f" | spam {y_test.mean():.2%}")
print(f"Train normalisé : moyenne max |{np.abs(X_train_scaled.mean(0)).max():.1e}|, écart-type moyen {X_train_scaled.std(0).mean():.3f}")
print(f"Test normalisé  : moyenne max |{np.abs(X_test_scaled.mean(0)).max():.2f}|, écart-type moyen {X_test_scaled.std(0).mean():.3f}")

# %% [markdown]
# Le train a une moyenne nulle et un écart-type de 1, le test seulement à peu près : c'est le signe attendu
# que les statistiques du test n'ont pas servi à l'ajustement.
#
# ## Étape 3 – Restructuration en tenseurs 3D
# Un LSTM attend `(batch_size, sequence_length, input_size)`. Chaque courriel devient une séquence de
# 57 pas de temps portant chacun une valeur scalaire : `(N, 57)` → `(N, 57, 1)`.

# %%
X_train_seq = X_train_scaled.reshape(-1, 57, 1)
X_test_seq = X_test_scaled.reshape(-1, 57, 1)

train_loader = DataLoader(TensorDataset(torch.tensor(X_train_seq), torch.tensor(y_train, dtype=torch.float32)),
                          batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(torch.tensor(X_test_seq), torch.tensor(y_test, dtype=torch.float32)),
                         batch_size=128)

bx, by = next(iter(train_loader))
print("X_train_seq :", X_train_seq.shape, "| X_test_seq :", X_test_seq.shape)
print("Un batch    :", tuple(bx.shape), tuple(by.shape), "|", len(train_loader), "batches par époque")

# %% [markdown]
# ## Étape 4 – Conception et entraînement du modèle TabularLSTM
# ### 4.1 Architecture

# %%
class TabularLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_dim=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        # État caché de la dernière couche au dernier pas de temps
        return self.fc(hidden[-1]).squeeze(1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
model_tab = TabularLSTM().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model_tab.parameters(), lr=1e-3)

print(model_tab)
print("Paramètres entraînables :", sum(p.numel() for p in model_tab.parameters()), "| Matériel :", device)

# %% [markdown]
# ### 4.2 Entraînement sur 25 époques
# La perte sur le test est seulement **enregistrée** pour tracer la courbe : elle ne sert à aucun choix
# (ni arrêt anticipé, ni sélection d'époque).

# %%
def entrainer(model, loader, epochs=25):
    """Entraîne avec BCEWithLogitsLoss + Adam(1e-3) ; renvoie les pertes moyennes par époque."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    pertes = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            opt.step()
            total += loss.item() * len(by)
        pertes.append(total / len(loader.dataset))
    return pertes


EPOCHS = 25
perte_train, perte_test, temps_lstm = [], [], 0.0
for epoch in range(EPOCHS):
    model_tab.train()
    debut, total = time.perf_counter(), 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model_tab(bx), by)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(by)
    temps_lstm += time.perf_counter() - debut      # le suivi ci-dessous n'est pas compté
    perte_train.append(total / len(y_train))

    model_tab.eval()
    with torch.no_grad():
        perte_test.append(sum(criterion(model_tab(bx.to(device)), by.to(device)).item() * len(by)
                              for bx, by in test_loader) / len(y_test))
    if epoch == 0 or (epoch + 1) % 5 == 0:
        print(f"Époque {epoch + 1:2d}/{EPOCHS} | perte train {perte_train[-1]:.4f} | perte test {perte_test[-1]:.4f}")
print(f"Temps d'entraînement du LSTM : {temps_lstm:.1f} s")

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(range(1, EPOCHS + 1), perte_train, color=BLEU, lw=2, label="Entraînement")
ax.plot(range(1, EPOCHS + 1), perte_test, color=ORANGE, lw=2, label="Test")
ax.set(title="Perte BCE du TabularLSTM", xlabel="Époque", ylabel="Perte", ylim=(0, None))
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "02_courbe_apprentissage.png")
plt.show()

# %% [markdown]
# L'essentiel de l'apprentissage se fait dans les cinq premières époques, puis la perte baisse lentement.
# Les deux courbes restent proches : pas de surapprentissage marqué au bout de 25 époques.

# %% [markdown]
# ## Étape 5 – Benchmarking et discussion critique
# ### 5.1 Évaluation du TabularLSTM

# %%
def predire(model, loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for bx, _ in loader:
            probs.extend(torch.sigmoid(model(bx.to(device))).cpu().numpy())
    return np.array(probs)


def temps_inference(f, repetitions=20):
    """Temps médian (ms) pour prédire tout le jeu de test, après un premier appel de chauffe."""
    f()
    durees = []
    for _ in range(repetitions):
        t = time.perf_counter()
        f()
        durees.append(time.perf_counter() - t)
    return 1000 * float(np.median(durees))


def mesures(y_vrai, p):
    pred = (p >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y_vrai, pred), "Précision (spam)": precision_score(y_vrai, pred),
            "Rappel (spam)": recall_score(y_vrai, pred), "F1 (spam)": f1_score(y_vrai, pred),
            "PR-AUC": average_precision_score(y_vrai, p), "ROC-AUC": roc_auc_score(y_vrai, p)}


y_probs = predire(model_tab, test_loader)
y_preds = (y_probs >= 0.5).astype(int)
inf_lstm = temps_inference(lambda: predire(model_tab, test_loader))

print("=== Résultats LSTM - Spambase ===")
for k, v in mesures(y_test, y_probs).items():
    print(f"{k:<17}: {v:.4f}")
print("Matrice de confusion [[VN FP] [FN VP]] :", confusion_matrix(y_test, y_preds).tolist())
print(f"Temps d'inférence : {inf_lstm:.1f} ms pour {len(y_test)} courriels, soit {1000 * inf_lstm / len(y_test):.0f} µs par courriel")
print(classification_report(y_test, y_preds, target_names=["Non-Spam (0)", "Spam (1)"], digits=4))

# %% [markdown]
# ### 5.2 Comparaison avec un Random Forest (partie optionnelle)
# Mêmes `X_train` et `X_test`, en 2D. Les forêts sont insensibles à l'échelle, la standardisation n'est donc pas nécessaire.

# %%
rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
t = time.perf_counter()
rf.fit(X_train, y_train)
temps_rf = time.perf_counter() - t
p_rf = rf.predict_proba(X_test)[:, 1]
inf_rf = temps_inference(lambda: rf.predict_proba(X_test))

tableau = pd.DataFrame({
    "TabularLSTM": {**mesures(y_test, y_probs), "Entraînement (s)": temps_lstm, "Inférence test (ms)": inf_lstm},
    "Random Forest": {**mesures(y_test, p_rf), "Entraînement (s)": temps_rf, "Inférence test (ms)": inf_rf}})
print(tableau.round(4).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
for ax, nom, p in zip(axes, ["TabularLSTM", "Random Forest"], [y_probs, p_rf]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, (p >= 0.5).astype(int)),
                           display_labels=["Non-Spam", "Spam"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(title=nom, xlabel="Classe prédite", ylabel="Classe réelle")
    ax.grid(False)
fig.tight_layout()
fig.savefig(FIG / "03_matrices_confusion.png")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for nom, p, c in [("TabularLSTM", y_probs, BLEU), ("Random Forest", p_rf, ORANGE)]:
    fpr, tpr, _ = roc_curve(y_test, p)
    prec, rap, _ = precision_recall_curve(y_test, p)
    axes[0].plot(fpr, tpr, color=c, lw=2, label=f"{nom} (AUC = {roc_auc_score(y_test, p):.4f})")
    axes[1].plot(rap, prec, color=c, lw=2, label=f"{nom} (AP = {average_precision_score(y_test, p):.4f})")
axes[0].plot([0, 1], [0, 1], "--", color=GRIS, lw=1)
axes[0].set(title="Courbe ROC", xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs")
axes[1].axhline(y_test.mean(), ls="--", color=GRIS, lw=1)
axes[1].set(title="Courbe précision-rappel", xlabel="Rappel", ylabel="Précision", ylim=(0.35, 1.02))
axes[0].legend(frameon=False, loc="lower right")
axes[1].legend(frameon=False, loc="center left")
fig.tight_layout()
fig.savefig(FIG / "04_roc_precision_rappel.png")
plt.show()

# %% [markdown]
# ### 5.3 L'ordre des colonnes a-t-il un sens ?
# Pour répondre à la dernière question de l'énoncé par une mesure et non par une opinion, on réentraîne le même
# LSTM en changeant seulement l'ordre des 57 colonnes (identique pour tous les courriels), avec trois graines chacun :
#
# - **origine** : l'ordre du fichier ;
# - **mélangé** : une permutation aléatoire ;
# - **importants à la fin / au début** : colonnes triées selon l'importance du Random Forest, calculée sur le train.

# %%
def essai(graine, ordre):
    torch.manual_seed(graine)
    tr = DataLoader(TensorDataset(torch.tensor(X_train_seq[:, ordre]), torch.tensor(y_train, dtype=torch.float32)),
                    batch_size=64, shuffle=True)
    te = DataLoader(TensorDataset(torch.tensor(X_test_seq[:, ordre]), torch.tensor(y_test, dtype=torch.float32)), batch_size=128)
    m = TabularLSTM().to(device)
    entrainer(m, tr, EPOCHS)
    return mesures(y_test, predire(m, te))


croissant = np.argsort(rf.feature_importances_)     # du moins au plus important
print("10 attributs les plus importants (position 1 à 57 dans le fichier) :")
print(", ".join(f"{noms[i]} ({i + 1})" for i in croissant[::-1][:10]))
print()

lignes = []
for g in (0, 1, 2):
    for nom, o in {"origine": np.arange(57), "mélangé": np.random.default_rng(g).permutation(57),
                   "importants à la fin": croissant, "importants au début": croissant[::-1].copy()}.items():
        lignes.append({"Ordre": nom, "Graine": g, **essai(g, o)})
ordre = pd.DataFrame(lignes)
resume = ordre.groupby("Ordre", sort=False)[["F1 (spam)", "PR-AUC", "ROC-AUC"]].agg(["mean", "std"])
print(ordre[["Ordre", "Graine", "F1 (spam)", "PR-AUC", "ROC-AUC"]].sort_values(["Ordre", "Graine"]).round(4).to_string(index=False))
print()
print(resume.round(4).to_string())

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, nom in enumerate(resume.index):
    v = ordre.loc[ordre["Ordre"] == nom, "F1 (spam)"]
    ax.scatter(v, [i] * len(v), color=BLEU, s=45, alpha=0.75, zorder=3)
    ax.plot([v.mean()] * 2, [i - 0.25, i + 0.25], color=ORANGE, lw=2.5, zorder=4)
ax.axvline(f1_score(y_test, (p_rf >= 0.5).astype(int)), color=GRIS, ls="--", lw=1.2)
ax.text(f1_score(y_test, (p_rf >= 0.5).astype(int)), -0.62, "Random Forest", color=GRIS, ha="center", fontsize=9)
ax.set(title="F1 du LSTM selon l'ordre des colonnes (points : graines, trait : moyenne)\n", xlabel="F1 (spam) sur le test", yticks=range(len(resume)))
ax.set_yticklabels(resume.index)
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(FIG / "05_ordre_des_colonnes.png")
plt.show()

# %% [markdown]
# ### 5.4 Effet des lignes en double
# Le découpage de l'énoncé est fait sans dédoublonnage : certains courriels du test existent à l'identique dans le train.
# On vérifie que cela ne fausse pas les conclusions en réévaluant les deux modèles sans ces courriels.

# %%
vus = {ligne.tobytes() for ligne in X_train}
nouveau = np.array([ligne.tobytes() not in vus for ligne in X_test])
print(f"Courriels du test déjà présents dans le train : {int((~nouveau).sum())} / {len(X_test)}")
sans_doublons = pd.DataFrame({"TabularLSTM": mesures(y_test[nouveau], y_probs[nouveau]),
                              "Random Forest": mesures(y_test[nouveau], p_rf[nouveau])})
print(sans_doublons.round(4).to_string())

# %%
resultats = {
    "test": tableau.to_dict(),
    "matrices_confusion": {"TabularLSTM": confusion_matrix(y_test, y_preds).tolist(),
                           "Random Forest": confusion_matrix(y_test, (p_rf >= 0.5).astype(int)).tolist()},
    "ordre_des_colonnes": ordre.to_dict("records"),
    "test_sans_doublons": sans_doublons.to_dict(),
}
Path("resultats.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

# %% [markdown]
# Retirer ces 106 courriels fait perdre environ un demi-point de F1 aux deux modèles et ne change pas le classement.
#
# ### 5.5 Discussion critique
#
# **Précision et temps d'entraînement.** Sur le même test, le Random Forest devance le LSTM sur toutes les métriques :
# F1 de 0,930 contre 0,886, ROC-AUC de 0,983 contre 0,961. Il commet surtout moins de faux positifs (19 contre 48), l'erreur
# la plus gênante pour un filtre anti-spam puisqu'elle écarte un courriel légitime. Il s'entraîne en moins d'une seconde
# sur CPU, contre plusieurs dizaines de secondes pour le LSTM, et il se passe de normalisation.
#
# **Pertinence structurelle du LSTM.** Les 57 colonnes sont des statistiques globales du courriel : « your » en position 21
# ne précède pas « $ » en position 53. L'axe temporel créé par le `reshape` est donc artificiel. L'expérience 5.3 le précise :
#
# 1. Mélanger les colonnes fait passer le F1 moyen de 0,868 à 0,800. Le LSTM **dépend** donc de l'ordre, alors que
#    l'information contenue dans les données est rigoureusement la même.
# 2. Cette dépendance ne révèle pas une structure temporelle. Trier les colonnes par importance, un ordre sans aucun sens
#    linguistique, donne d'aussi bons résultats que l'ordre d'origine (0,875 avec les plus importantes à la fin).
# 3. Une explication plausible est la mémoire du réseau : la décision ne lit que l'état caché du dernier pas. Dans le fichier,
#    cinq des sept attributs les plus importants (`!`, `$` et les trois longueurs de majuscules) sont justement en positions
#    52 à 57, regroupés près de la sortie. Les placer au début dégrade peu le score (0,856) ; les disperser au hasard parmi
#    des dizaines de valeurs peu informatives le dégrade nettement. Le regroupement semble donc compter plus que la position seule.
#
# Un bon modèle tabulaire ne devrait pas dépendre d'un ordre arbitraire. Ici, cette sensibilité est un défaut, et même
# le meilleur ordre testé reste sous le Random Forest.
#
# **Limites.** Un seul découpage train/test et trois graines par ordre : les écarts de l'ordre du point de F1 entre ordres
# non aléatoires ne sont pas concluants. Le modèle évalué en 5.1 (graine 42, F1 = 0,886) est un peu au-dessus de la moyenne des trois
# autres graines (0,868). Aucun hyperparamètre n'a été optimisé, conformément à l'énoncé. Les courriels datent de 1999.
#
# **Conclusion.** Le LSTM fonctionne sur ces données, mais il n'est pas l'outil adapté : plus lent, moins précis et sensible
# à l'ordre des colonnes. Il redeviendrait pertinent sur le **texte brut** des courriels, où l'ordre des mots porte un sens.
