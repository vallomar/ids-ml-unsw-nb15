<div align="center">

# 🛡️ Système de Détection d'Intrusions (IDS) par Apprentissage Automatique

**LSTM vs Random Forest vs XGBoost sur UNSW-NB15 — avec un contrôle strict des fuites de données**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RF-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-189FDD)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

*Projet de fin de semestre — IA et Cybersécurité — FST, Université de Nouakchott*
**Omar Med Vall** · Matricule **C22452**

📄 [**Rapport complet (PDF)**](docs/Rapport_IDS_Omar_Med_Vall_C22452.pdf)

</div>

---

## 🎯 Objectifs

1. **Auditer et préparer** les données réseau : supprimer les fuites d'information, gérer le déséquilibre.
2. **Sélectionner les attributs** par une méthode formelle (**Information Mutuelle**, validée par **SHAP**).
3. **Développer deux architectures** : un modèle séquentiel **LSTM** et un modèle tabulaire de référence (**Random Forest**, + **XGBoost**).
4. **Évaluer** avec des métriques orientées sécurité (matrices de confusion, précision/rappel/F1 par classe, coût FN/FP).

## 🔍 Points clés de la méthodologie

| Étape | Décision | Pourquoi |
|---|---|---|
| Jeu de données | UNSW-NB15 (175,341 flux, 45 colonnes) | Trafic moderne, 9 familles d'attaques, familles rares (Worms) |
| Sondes de fuite | `id` seul → **95.4 %** d'exactitude, `sttl` seul → **92.2 %** | Identifiants et artefacts du banc d'essai (TTL, ISN TCP) **supprimés** |
| Doublons | **74,074** doublons + 458 ambigus retirés **avant** le split | Une copie en train et une en test = scores gonflés |
| Ordre du fichier | Trié par classe (label précédent → 95.3 %) | Pas de fenêtres glissantes naïves pour le LSTM |
| Split | 80/20 **stratifié par famille d'attaque** | Préserve les attaques rares dans le test |
| Mise à l'échelle | log1p + `RobustScaler` **ajustés sur le train seul** | Flux très dispersés, valeurs extrêmes |
| Déséquilibre | Pénalisation par coût (`class_weight`, `scale_pos_weight`) | Pas de SMOTE (flux synthétiques irréalistes) |
| Sélection | Information Mutuelle, k choisi sur validation : **60 → 25** | 23/25 attributs communs avec le top-k SHAP |

## 📊 Résultats (test, 20,162 flux, seuil 0,5)

| Modèle | Jeu (attributs) | F1 macro | Précision att. | Rappel att. | FP | FN | ROC-AUC | Entraînement | Latence unitaire |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | complet (60) | 93.14 % | 91.25 % | 95.04 % | 896 | 488 | 0.9855 | 15.2 s | 10.11 ms |
| XGBoost | complet (60) | 93.40 % | 91.76 % | 94.99 % | 839 | 492 | 0.9867 | 5.0 s | 0.18 ms |
| LSTM | complet (60) | 91.27 % | 87.69 % | 95.51 % | 1318 | 441 | 0.9778 | 34.6 s | 8.22 ms |
| Random Forest | réduit (25) | 92.95 % | 91.11 % | 94.78 % | 909 | 513 | 0.9843 | 21.2 s | 11.21 ms |
| XGBoost | réduit (25) | 93.14 % | 91.38 % | 94.88 % | 880 | 503 | 0.9858 | 2.5 s | 0.20 ms |
| LSTM | réduit (25) | 90.33 % | 85.12 % | 97.19 % | 1670 | 276 | 0.9721 | 28.6 s | 9.11 ms |

<p align="center">
  <img src="reports/figures/08_confusion_matrices.png" width="85%"><br>
  <img src="reports/figures/09_comparison.png" width="85%"><br>
  <img src="reports/figures/12_cost_threshold.png" width="85%">
</p>

**À retenir**
- **XGBoost** : meilleur compromis précision / légèreté (≈ 0,2 ms par flux) → choix de production.
- **LSTM** : rappel le plus élevé (le moins d'intrusions manquées) et coût SOC le plus faible au seuil 0,5 (coût = 10·FN + 1·FP), au prix de plus de fausses alertes.
- La réduction 60 → 25 attributs coûte < 0,3 point de F1 pour les modèles à arbres.
- Nos ~93 % de F1 macro sont inférieurs aux 98–99 % souvent publiés sur UNSW-NB15 : c'est exactement la fuite d'information évitée.

## 🗂️ Structure du dépôt

```
ids-ml-unsw-nb15/
├── src/ids/
│   ├── config.py             # chemins, graine, colonnes de fuite, hyperparamètres
│   ├── data.py               # chargement, dictionnaire des attributs, audit, nettoyage
│   ├── preprocessing.py      # split stratifié + Preprocessor ajusté sur le train
│   ├── feature_selection.py  # Information Mutuelle, choix de k, SHAP
│   ├── models.py             # LSTM (Keras), Random Forest, XGBoost
│   ├── evaluation.py         # métriques, latence, détection par famille, coût
│   └── plots.py              # figures du rapport
├── scripts/
│   ├── download_data.sh      # récupère UNSW_NB15_training-set.csv
│   ├── run_pipeline.py       # pipeline complet → reports/
│   └── build_report.py       # génère le PDF
├── reports/
│   ├── figures/              # 13 figures
│   └── results/              # CSV / JSON (métriques, IM, SHAP, dictionnaire…)
├── docs/Rapport_IDS_Omar_Med_Vall_C22452.pdf
├── tests/test_pipeline.py    # tests anti-fuite
└── TP10/                     # TP10 : détection de spam par LSTM (indépendant)
```

## 🚀 Reproduire

```bash
git clone https://github.com/vallomar/ids-ml-unsw-nb15.git
cd ids-ml-unsw-nb15
pip install -r requirements.txt
bash scripts/download_data.sh        # données UNSW-NB15
python scripts/run_pipeline.py       # ≈ 4 min sur CPU, graine 42
python scripts/build_report.py       # régénère le rapport PDF
pytest -q                            # tests anti-fuite
```

## 📬 Travaux pratiques du module

| TP | Sujet | Résultat |
|---|---|---|
| [**TP10**](TP10/) | Détection de spam sur données tabulaires (Spambase) : LSTM PyTorch comparé à un Random Forest | F1 : LSTM 0,886, Random Forest 0,930 |

Le TP10 est indépendant du projet IDS : il a son propre [README](TP10/README.md), son [notebook exécuté](TP10/tp10_spam_lstm.ipynb) et ses dépendances.

## 📚 Référence

N. Moustafa, J. Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS, IEEE, 2015.

## 👤 Auteur

**Omar Med Vall** — Master MLDS, FST, Université de Nouakchott · [@vallomar](https://github.com/vallomar) · mdvallahmedomar@gmail.com

Licence [MIT](LICENSE).
