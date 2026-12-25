# TP10 – Détection de spam sur données tabulaires avec un LSTM

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

| | |
|---|---|
| **Module** | IA et Cybersécurité – Travaux pratiques |
| **Établissement** | Faculté des Sciences et Techniques, Université de Nouakchott |
| **Étudiant** | Omar Med Vall – C22452 (Master MLDS) |
| **À lire en premier** | [`tp10_spam_lstm.ipynb`](tp10_spam_lstm.ipynb), déjà exécuté, avec résultats et graphiques |

Ce TP entraîne un LSTM à deux couches sur 57 attributs numériques décrivant des courriels, puis le compare à un
Random Forest. La question de fond : un modèle séquentiel a-t-il un sens quand les colonnes n'ont pas d'ordre temporel ?

## Résultats

Mesures sur le jeu de test (921 courriels, seuil 0,5) :

| Métrique | TabularLSTM | Random Forest |
|---|---|---|
| Accuracy | 0,9088 | **0,9457** |
| Précision (spam) | 0,8720 | **0,9459** |
| Rappel (spam) | 0,9008 | **0,9146** |
| F1-score (spam) | 0,8862 | **0,9300** |
| PR-AUC | 0,9513 | **0,9784** |
| ROC-AUC | 0,9612 | **0,9834** |
| Faux positifs / faux négatifs | 48 / 36 | **19 / 31** |
| Temps d'entraînement (CPU, 2 cœurs) | 25,0 s | **0,3 s** |
| Temps d'inférence (921 courriels) | 69 ms | **23 ms** |

<p align="center">
  <img src="figures/03_matrices_confusion.png" width="49%" alt="Matrices de confusion du LSTM et du Random Forest" />
  <img src="figures/04_roc_precision_rappel.png" width="49%" alt="Courbes ROC et précision-rappel" />
</p>

**Conclusion.** Le LSTM fonctionne, mais le Random Forest fait mieux sur toutes les métriques, avec un entraînement
nettement plus rapide et moins de courriels légitimes classés à tort comme spam.

## Correspondance avec l'énoncé

| Étape | Demandé | Réalisation |
|---|---|---|
| 1 | Chargement ARFF, `float32`, audit | 4601 courriels, 57 attributs, aucune valeur manquante, maxima de quelques unités à 15 841 |
| 2 | Découpage 80/20 stratifié, `StandardScaler` sans fuite | 3680 / 921, 39,4 % de spam des deux côtés, normalisation ajustée sur le train seul |
| 3 | Tenseurs 3D et `DataLoader` | `(3680, 57, 1)` et `(921, 57, 1)` |
| 4 | `TabularLSTM` et entraînement | 2 couches, 64 unités, dropout 0,2, `hidden[-1]` → `Linear(64, 1)` ; 25 époques, `BCEWithLogitsLoss`, Adam 1e-3 |
| 5.1 | Évaluation | F1, PR-AUC, ROC-AUC, matrice de confusion, temps d'inférence |
| 5.2 | Comparaison (optionnelle) | Random Forest sur le même découpage et analyse critique |

Deux vérifications ont été ajoutées à l'énoncé : l'effet de l'ordre des colonnes et celui des lignes en double.

## L'ordre des colonnes a-t-il un sens ?

Le même LSTM est réentraîné en changeant uniquement l'ordre des 57 colonnes, avec trois graines par ordre :

| Ordre des colonnes | F1 moyen | Écart-type |
|---|---|---|
| Importants à la fin | 0,875 | 0,003 |
| Ordre du fichier | 0,868 | 0,010 |
| Importants au début | 0,856 | 0,015 |
| Mélangé au hasard | 0,800 | 0,011 |

<p align="center"><img src="figures/05_ordre_des_colonnes.png" width="75%" alt="F1 du LSTM selon l'ordre des colonnes" /></p>

Le LSTM dépend donc de l'ordre des colonnes, alors que l'information est identique dans tous les cas. Ce n'est pas une
structure temporelle : un tri par importance, sans signification linguistique, fait aussi bien que l'ordre d'origine.
Pour des données tabulaires, cette sensibilité est un défaut. Un LSTM serait plus pertinent sur le texte brut des courriels.

## Limites

- Un seul découpage train/test, trois graines par ordre et aucun réglage d'hyperparamètres (valeurs de l'énoncé).
- 106 courriels du test existent à l'identique dans le train. Sans eux, les deux F1 baissent d'environ un demi-point et le classement reste le même.
- Les courriels datent de 1999 : ces scores ne disent rien du spam actuel.

## Exécution

```bash
git clone https://github.com/vallomar/ids-ml-unsw-nb15.git
cd ids-ml-unsw-nb15/TP10
pip install -r requirements.txt

jupyter notebook tp10_spam_lstm.ipynb   # version notebook
python tp10_spam_lstm.py                # même code en script
```

Compter environ six minutes sur CPU pour l'ensemble, dont moins d'une minute pour le modèle principal.

```text
data/emailspam_numeric.txt   jeu de données (ARFF)
tp10_spam_lstm.ipynb         notebook exécuté
tp10_spam_lstm.py            même contenu en script Python
figures/                     graphiques générés
resultats.json               toutes les mesures
```

## Données

Le fichier `emailspam_numeric.txt` n'étant pas joint à l'énoncé, `data/` contient la version ARFF publique de **Spambase**,
qui correspond à la description du TP (57 attributs, cible 0/1, longueur totale de majuscules supérieure à 15 000),
enregistrée sous le nom attendu. Pour utiliser le fichier du cours, il suffit de le remplacer.

> Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999). *Spambase*. UCI Machine Learning Repository. https://doi.org/10.24432/C53G6X
