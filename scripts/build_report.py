"""Builds the PDF report (Livrable 1 + Livrable 2) from reports/results and reports/figures.

    python scripts/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ids import config as C  # noqa: E402

AUTHOR, MATRICULE = "Omar Med Vall", "C22452"
REPO = "https://github.com/vallomar/ids-ml-unsw-nb15"
OUT = ROOT / "docs" / "Rapport_IDS_Omar_Med_Vall_C22452.pdf"

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("DV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

NAVY = colors.HexColor("#1e3a8a"); BLUE = colors.HexColor("#2563eb")
LIGHT = colors.HexColor("#eff6ff"); GREY = colors.HexColor("#6b7280")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=9.6, leading=13.6,
                      alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.6, leading=9.6, alignment=0, spaceAfter=0)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8, leading=10, textColor=GREY,
                     alignment=TA_CENTER, spaceAfter=9)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=15, leading=19, textColor=NAVY,
                    spaceBefore=6, spaceAfter=8, alignment=0)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=11.5, leading=15, textColor=NAVY,
                    spaceBefore=8, spaceAfter=4, alignment=0)
H3 = ParagraphStyle("h3", parent=BODY, fontName="DV-B", fontSize=9.8, leading=13, textColor=BLUE,
                    spaceBefore=5, spaceAfter=2, alignment=0)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            lvl = 0 if f.style.name == "h1" else 1
            key = f"h{id(f)}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (lvl, f.getPlainText(), self.page, key))
            self.canv.addOutlineEntry(f.getPlainText(), key, level=lvl)


def P(t, s=BODY): return Paragraph(t, s)
def bullets(items): return [Paragraph(i, BUL, bulletText="•") for i in items]


def fig(name, width=16, caption=None):
    path = C.FIG_DIR / name
    img = Image(str(path)); r = img.imageHeight / img.imageWidth
    img.drawWidth = width * cm; img.drawHeight = width * cm * r
    out = [img]
    if caption:
        out.append(P(caption, CAP))
    return KeepTogether(out)


def table(data, widths, header_bg=NAVY, font=7.8, zebra=True, align_right_from=1):
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), ParagraphStyle(
        "c", fontName="DV-B" if i == 0 else "DV", fontSize=font, leading=font + 2.2,
        textColor=colors.white if i == 0 else colors.black)) for c in row] for i, row in enumerate(data)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), header_bg), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
          ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]
    if zebra:
        for r in range(1, len(data)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def pct(x, d=2): return f"{100 * x:.{d}f} %"
def num(x): return f"{int(x):,}".replace(",", " ")


def on_page(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setFont("DV", 7.5); canv.setFillColor(GREY)
    canv.drawString(2 * cm, 1.2 * cm, f"{AUTHOR} — {MATRICULE}  |  IA et Cybersécurité — Système IDS")
    canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canv.setStrokeColor(colors.HexColor("#cbd5e1")); canv.line(2 * cm, A4[1] - 1.4 * cm, A4[0] - 2 * cm, A4[1] - 1.4 * cm)
    canv.drawString(2 * cm, A4[1] - 1.25 * cm, "Université de Nouakchott — FST — Département Informatique")
    canv.drawRightString(A4[0] - 2 * cm, A4[1] - 1.25 * cm, "Projet de fin de semestre")
    canv.restoreState()


def cover():
    t = ParagraphStyle("t", parent=BODY, alignment=TA_CENTER)
    out = [Spacer(1, 1.2 * cm),
           P("<b>Université de Nouakchott</b>", ParagraphStyle("u", parent=t, fontSize=14, leading=18)),
           P("Faculté des Sciences et Techniques — Département Informatique", ParagraphStyle("u2", parent=t, fontSize=11)),
           Spacer(1, 0.4 * cm),
           P("Module : IA et Cybersécurité — Projet de fin de semestre", ParagraphStyle("u3", parent=t, fontSize=10.5, textColor=GREY)),
           Spacer(1, 2.6 * cm)]
    box = Table([[P("<b>Développement d'un Système de Détection d'Intrusions (IDS) par Apprentissage Automatique</b>",
                    ParagraphStyle("tt", parent=t, fontSize=19, leading=25, textColor=colors.white))],
                 [P("LSTM vs Random Forest / XGBoost sur UNSW-NB15 — Méthodologie, résultats et analyse opérationnelle SOC",
                    ParagraphStyle("st", parent=t, fontSize=10.5, leading=14, textColor=colors.HexColor("#dbeafe")))]],
                colWidths=[16 * cm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("TOPPADDING", (0, 0), (-1, -1), 14),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 14), ("LEFTPADDING", (0, 0), (-1, -1), 18),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 18)]))
    out += [box, Spacer(1, 0.6 * cm),
            P("Livrable 1 : Méthodologie et Conception Technique<br/>Livrable 2 : Résultats, Analyse Comparative et Discussion",
              ParagraphStyle("lv", parent=t, fontSize=10.5, leading=15)),
            Spacer(1, 3.0 * cm)]
    info = Table([[P("<b>Réalisé par</b>", BODY), P(AUTHOR, BODY)],
                  [P("<b>Matricule</b>", BODY), P(MATRICULE, BODY)],
                  [P("<b>Filière</b>", BODY), P("Master MLDS — Intelligence Artificielle", BODY)],
                  [P("<b>Code source</b>", BODY), P(f'<link href="{REPO}" color="#2563eb">{REPO}</link>', BODY)],
                  [P("<b>Date</b>", BODY), P("Décembre 2026 — Année universitaire 2026-2027", BODY)]],
                 colWidths=[4 * cm, 10.5 * cm])
    info.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    out += [info, PageBreak()]
    return out


def build():
    S = json.loads((C.RES_DIR / "summary.json").read_text())
    T = pd.read_csv(C.RES_DIR / "model_comparison.csv")
    D = pd.read_csv(C.RES_DIR / "data_dictionary.csv")
    O = pd.read_csv(C.RES_DIR / "outliers.csv")
    PC = pd.read_csv(C.RES_DIR / "per_category_detection.csv", index_col=0)
    A, CL, SP, SEL, COST = S["audit"], S["cleaning"], S["split"], S["selection"], S["cost"]
    r = lambda m, f: T[(T.model == m) & (T.features == f)].iloc[0]  # noqa: E731
    rf, xg, ls = r("Random Forest", "réduit"), r("XGBoost", "réduit"), r("LSTM", "réduit")
    rff, xgf, lsf = r("Random Forest", "complet"), r("XGBoost", "complet"), r("LSTM", "complet")
    n_test_normal = int(rf.TN + rf.FP); n_test_attack = int(rf.TP + rf.FN)
    k = SEL["k_star"]; nfeat = SP["n_features_encoded"]

    story = cover()
    # ---------------------------------------------------------------- TOC + résumé
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t0", fontName="DV-B", fontSize=9.5, leading=14, leftIndent=0),
                       ParagraphStyle("t1", fontName="DV", fontSize=8.8, leading=12, leftIndent=14)]
    story += [P("Table des matières", H1), toc, Spacer(1, 0.4 * cm), P("Résumé", H2)]
    story.append(P(
        f"Ce rapport documente la conception et l'évaluation d'un système de détection d'intrusions réseau "
        f"(IDS) par apprentissage automatique sur le benchmark <b>UNSW-NB15</b> ({num(A['n_rows'])} flux, "
        f"45 colonnes). L'audit préliminaire révèle trois sources de fuite d'information qui gonflent "
        f"artificiellement les scores : l'identifiant de ligne <i>id</i> (exactitude {pct(A['leakage_probe_acc']['id'],1)} "
        f"à lui seul), les attributs TTL propres au banc d'essai (<i>sttl</i> : {pct(A['leakage_probe_acc']['sttl'],1)}) et "
        f"{num(CL['exact_duplicates_removed'])} doublons qui se retrouveraient à la fois en apprentissage et en test. "
        f"Après nettoyage ({num(CL['rows_out'])} flux uniques), découpage stratifié 80/20, mise à l'échelle robuste ajustée "
        f"sur l'entraînement seul et sélection par <b>Information Mutuelle</b> ({nfeat} → {k} attributs), "
        f"un <b>LSTM</b> empilé est comparé à une <b>Forêt Aléatoire</b> (modèle tabulaire de référence) et à "
        f"<b>XGBoost</b>. Sur le jeu réduit, XGBoost obtient le meilleur F1 macro ({pct(xg.f1_macro)}) avec une latence de "
        f"{xg.single_flow_ms:.2f} ms par flux ; le LSTM détecte le plus d'intrusions (rappel attaque {pct(ls.recall_attack)}, "
        f"{num(ls.FN)} faux négatifs contre {num(rf.FN)} pour la RF) au prix de {num(ls.FP)} fausses alertes. "
        f"La réduction de dimension coûte moins de {100*(xgf.f1_macro-xg.f1_macro)+0.05:.1f} point de F1 pour les modèles à arbres. "
        f"Une analyse de coût SOC (FN = 10 × FP) montre que le seuil de décision doit être abaissé "
        f"(≈ {COST['XGBoost']['best_thr']:.2f}) pour un déploiement orienté sécurité."))
    story.append(PageBreak())

    # =========================================================== LIVRABLE 1
    story.append(P("Livrable 1 — Méthodologie et Conception Technique", H1))
    story.append(P("Ce livrable décrit toute la chaîne de traitement, des données brutes à la définition des "
                   "architectures. Chaque décision est implémentée dans le dépôt (module <font name='DV'>src/ids</font>) et "
                   "reproductible avec <font name='DV'>python scripts/run_pipeline.py</font> (graine aléatoire fixée à 42)."))
    story.append(P("1. Données et audit préliminaire", H2))
    story.append(P("1.1 Sélection du jeu de données", H3))
    story.append(P(
        "Trois benchmarks étaient proposés. <b>NSL-KDD</b> est dérivé de captures de 1998 : ses attaques et ses profils de "
        "trafic sont obsolètes. <b>CIC-IDS2017</b> est récent mais volumineux (≈ 2,8 M flux, 80 attributs) et très "
        "déséquilibré par journée. <b>UNSW-NB15</b> (UNSW Canberra, 2015) a été retenu : trafic moderne généré par l'outil "
        "IXIA PerfectStorm, 9 familles d'attaques contemporaines (Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, "
        "Reconnaissance, Shellcode, Worms), attributs issus d'Argus et Bro-IDS couvrant toutes les dimensions demandées "
        "(durée, volumes, flags TCP, inter-arrivées, gigue) et des familles rares (Worms : 0,07 %) qui permettent "
        f"d'évaluer réellement la gestion du déséquilibre. Nous utilisons la partition officielle "
        f"<i>UNSW_NB15_training-set.csv</i> ({num(A['n_rows'])} flux, 45 colonnes), redécoupée nous-mêmes en "
        "train/test stratifié comme l'exige le sujet."))
    story.append(P("1.2 Dictionnaire des attributs", H3))
    story.append(P("Le tableau 1 répertorie les 45 colonnes, leur type, leur interprétation réseau et la décision prise "
                   "lors de l'audit."))
    rows = [["Attribut", "Type", "Interprétation réseau", "Valeurs", "Décision"]]
    for _, d in D.iterrows():
        dec = d.decision
        color = "#dc2626" if dec.startswith("Supprimé") else ("#2563eb" if dec in ("Cible",) or dec.startswith("Exclu") else "#166534")
        rows.append([d.attribut, d.type, d.interpretation, num(d.n_uniques),
                     Paragraph(f"<font color='{color}'>{dec}</font>", SMALL)])
    story.append(table(rows, [2.9, 2.4, 6.4, 1.6, 3.3], font=7.0))
    story.append(P("Tableau 1 — Dictionnaire exhaustif des attributs UNSW-NB15.", CAP))

    story.append(P("1.3 Contrôle d'intégrité et prévention des fuites (data leakage)", H3))
    story.append(table([["Contrôle", "Résultat", "Traitement"],
                        ["Valeurs manquantes (NaN)", num(A["missing_values"]), "Aucune imputation nécessaire ; le service « - » (aucun service) est une modalité valide, recodée « none »."],
                        ["Valeurs infinies", num(A["infinite_values"]), "Aucune (contrôle np.isinf sur toutes les colonnes numériques)."],
                        ["Valeurs négatives", num(A["negative_values"]), "Aucune : log1p applicable à toutes les variables asymétriques."],
                        ["Doublons exacts (hors id)", num(A["exact_duplicates"]), f"Supprimés ; après retrait des colonnes de fuite, {num(CL['exact_duplicates_removed'])} lignes redondantes éliminées."],
                        ["Doublons ambigus (mêmes X, labels différents)", num(CL["ambiguous_rows_removed"]), "Supprimés : aucun signal apprenable, bruit d'étiquetage."],
                        ["Ordre du fichier", f"{num(A['label_changes_in_file_order'])} changements de label", f"Lignes triées par classe : « label de la ligne précédente » prédit le label à {pct(A['previous_row_label_acc'],1)}. Interdit les fenêtres glissantes sur l'ordre du fichier."]],
                       [4.2, 2.6, 9.8]))
    story.append(P("Tableau 2 — Audit d'intégrité du jeu brut.", CAP))
    story.append(P(
        "<b>Attributs d'identification contextuelle.</b> Le sujet impose l'élimination des identifiants qui faussent "
        "l'apprentissage. Plutôt que de les supprimer « par principe », nous avons mesuré leur pouvoir de fuite : un arbre "
        "de profondeur 4 entraîné sur <u>un seul</u> attribut (validation croisée 5 plis) atteint les exactitudes de la "
        f"figure 1, à comparer à la classe majoritaire ({pct(A['majority_baseline_acc'],1)})."))
    story.append(fig("02_leakage_probes.png", 12.5,
                     "Figure 1 — Sondes de fuite : un seul attribut contextuel suffit à « prédire » la classe."))
    story += bullets([
        f"<b>id</b> (numéro de ligne, équivalent du <i>Flow ID</i>) : {pct(A['leakage_probe_acc']['id'],1)}. Les flux normaux occupent les "
        "premiers identifiants, les attaques Generic les derniers ; le modèle apprendrait la position dans le fichier. <b>Supprimé.</b>",
        f"<b>sttl / dttl / ct_state_ttl</b> : {pct(A['leakage_probe_acc']['sttl'],1)}, {pct(A['leakage_probe_acc']['dttl'],1)}, "
        f"{pct(A['leakage_probe_acc']['ct_state_ttl'],1)}. Le TTL dépend du système d'exploitation et du nombre de sauts des "
        "machines du banc d'essai (sttl = 31 → 100 % normal ; sttl = 254 → 90 % attaque). C'est l'équivalent des adresses IP : "
        "le modèle reconnaîtrait <i>quelle machine</i> parle et non <i>quel comportement</i> elle a. <b>Supprimés.</b>",
        "<b>stcpb / dtcpb</b> : numéros de séquence TCP initiaux, aléatoires par connexion — identifiants sans sémantique. <b>Supprimés.</b>",
        "<b>srcip, dstip, sport, dsport, stime, ltime</b> : présents dans les CSV complets d'UNSW-NB15 (et Flow ID, IPs, Timestamp "
        "dans CIC-IDS2017). Absents de la partition utilisée, ils sont malgré tout supprimés défensivement par le code "
        "(<font name='DV'>config.IDENTIFIER_COLS</font>) si on change de source.",
        "<b>attack_cat</b> : version fine de la cible (fuite de cible). Retirée des variables explicatives, conservée uniquement "
        "pour la stratification et l'analyse par famille."])
    story.append(P(
        "<b>Doublons.</b> Supprimer les doublons <i>avant</i> le découpage est indispensable : sinon une copie d'un flux se "
        f"retrouve en apprentissage et l'autre en test, et le modèle est évalué sur des données qu'il a déjà vues. Le jeu passe de "
        f"{num(CL['rows_in'])} à <b>{num(CL['rows_out'])} flux uniques</b> ({num(CL['label_counts_out']['0'])} normaux, "
        f"{num(CL['label_counts_out']['1'])} attaques)."))
    story.append(fig("01_class_distribution.png", 13.5,
                     "Figure 2 — Effectifs par catégorie avant et après nettoyage (échelle logarithmique). Les familles Generic et Exploits étaient massivement dupliquées."))
    top_o = O.head(6)
    story.append(P(
        "<b>Valeurs aberrantes.</b> Le critère IQR (1,5 × écart interquartile) signale de nombreuses valeurs extrêmes : "
        + ", ".join(f"<i>{o.feature}</i> ({o.outlier_pct:.1f} %)" for _, o in top_o.iterrows()) +
        ". Or ces valeurs sont souvent le signal recherché (un DoS produit des débits extrêmes). Nous ne supprimons donc "
        "<b>aucun</b> flux aberrant ; leur influence est neutralisée par une transformation log1p, un RobustScaler "
        "(médiane / quantiles) et un écrêtage à ±10 après mise à l'échelle (section 2.1). Le détail par classe est fourni "
        "dans <font name='DV'>reports/results/outliers.csv</font>."))

    story.append(P("2. Prétraitement et ingénierie des données", H2))
    story.append(P("2.1 Normalisation / mise à l'échelle", H3))
    story.append(P(
        f"Les attributs réseau sont fortement asymétriques (volumes et débits en loi de puissance). Chaîne retenue : "
        f"(i) <b>log1p</b> sur les {len(SP['log1p_cols'])} variables numériques non négatives d'asymétrie &gt; 1 "
        "(liste décidée sur l'entraînement) ; (ii) <b>RobustScaler</b> centré sur la médiane et réduit par l'intervalle "
        "interquantile 5–95 %, insensible aux extrêmes contrairement au StandardScaler ; (iii) écrêtage à [−10, 10] pour "
        "stabiliser le LSTM. Les catégorielles <i>proto</i>, <i>service</i> et <i>state</i> sont encodées en one-hot sur leurs "
        f"modalités les plus fréquentes (8, 10 et 5) + « other », soit <b>{nfeat} variables</b> après encodage. "
        "<b>Toutes les statistiques (vocabulaires, médianes, quantiles, liste log1p) sont ajustées (fit) uniquement sur "
        "le sous-ensemble d'entraînement</b>, puis appliquées telles quelles au test (classe <font name='DV'>Preprocessor</font>, "
        "vérifié par un test unitaire)."))
    story.append(fig("03_scaling.png", 15, "Figure 3 — Distributions brutes (haut) et après log1p + RobustScaler (bas)."))
    story.append(P("2.2 Stratégie de partitionnement", H3))
    story.append(P(
        f"Découpage strict <b>80 / 20</b> ({num(SP['train'])} / {num(SP['test'])} flux), <b>stratifié sur la catégorie "
        "d'attaque</b> (et non seulement sur le label binaire) afin que chaque famille rare conserve la même proportion "
        f"dans les deux sous-ensembles. Un ensemble de validation de 15 % ({num(SP['val'])} flux) est prélevé "
        "<i>dans l'entraînement</i> pour choisir k et arrêter le LSTM ; le test n'est utilisé qu'une seule fois, pour "
        "l'évaluation finale."))
    cats = sorted(SP["train_cat"], key=lambda c: -SP["train_cat"][c])
    story.append(table([["Catégorie"] + cats] +
                       [["Train"] + [num(SP["train_cat"][c]) for c in cats]] +
                       [["Test"] + [num(SP["test_cat"][c]) for c in cats]] +
                       [["% test"] + [f"{100*SP['test_cat'][c]/SP['test']:.2f}" for c in cats]],
                       [1.7] + [1.49] * len(cats), font=6.3))
    story.append(P("Tableau 3 — Répartition stratifiée par famille.", CAP))
    story.append(P("2.3 Traitement du déséquilibre de classes", H3))
    story.append(P(
        f"Après déduplication, le problème binaire est quasi équilibré ({pct(1-SP['train_attack_ratio'],1)} normal / "
        f"{pct(SP['train_attack_ratio'],1)} attaque), mais les familles sont très déséquilibrées (Worms : "
        f"{num(SP['train_cat']['Worms'])} flux d'entraînement, soit {pct(SP['train_cat']['Worms']/SP['train'])}). "
        "Stratégie retenue : <b>pénalisation par coût</b> — <font name='DV'>class_weight='balanced_subsample'</font> pour la RF, "
        "<font name='DV'>scale_pos_weight</font> pour XGBoost et poids de classe <i>balanced</i> dans la perte du LSTM. "
        "Nous écartons le sous-échantillonnage (perte d'information sur le trafic bénin, déjà réduit par la déduplication) "
        "et SMOTE, qui interpole des flux synthétiques potentiellement irréalistes (paquets fractionnaires, combinaisons "
        "de flags impossibles) et qui, s'il était appliqué avant le découpage, créerait lui-même une fuite. Le coût "
        "asymétrique FN/FP est par ailleurs traité au niveau du seuil de décision (Livrable 2, §3)."))

    story.append(P("3. Sélection et réduction de dimension", H2))
    story.append(P(
        "<b>Méthode retenue : l'Information Mutuelle.</b> L'IM mesure la dépendance, linéaire ou non, entre chaque attribut et "
        "la classe sans hypothèse de distribution (estimateur k-plus-proches-voisins de Kraskov, k = 5). Elle est préférée à "
        "l'<b>ACP</b>, qui produit des composantes non interprétables (inutilisables par un analyste SOC), est non supervisée "
        "(maximise la variance, pas la séparabilité des attaques) et ne réduit pas le coût de collecte puisque toutes les "
        "variables d'origine restent nécessaires. Les valeurs <b>SHAP</b> dépendent d'un modèle déjà entraîné ; nous les "
        "utilisons comme validation indépendante. L'IM est calculée sur l'entraînement uniquement ; le nombre k est choisi "
        "sur la validation comme le plus petit k dont le F1 macro est à moins de 0,5 point du meilleur (principe de parcimonie)."))
    story.append(fig("04_mutual_information.png", 11.5,
                     f"Figure 4 — Classement des 30 premiers attributs par IM ; les {k} retenus sont en bleu."))
    ks = SEL["k_scores"]
    story.append(fig("05_k_selection.png", 11,
                     f"Figure 5 — F1 macro de validation selon k. k* = {k} (F1 = {100*ks[str(k)]:.2f} % contre "
                     f"{100*max(ks.values()):.2f} % au maximum et {100*ks[str(nfeat)]:.2f} % avec les {nfeat} variables)."))
    story.append(P(
        f"<b>Attributs retenus ({k})</b> : " + ", ".join(f"<i>{s}</i>" for s in SEL["selected"]) +
        f". On y retrouve les volumes (sbytes, dbytes, smean, dmean), les délais de la poignée de main TCP (tcprtt, synack, "
        "ackdat), les inter-arrivées et la gigue, et les compteurs de connexions récentes (ct_*). "
        f"<b>Validation SHAP</b> : {SEL['mi_shap_overlap']} des {k} attributs du top-k SHAP (XGBoost, TreeSHAP exact) figurent "
        "aussi dans le top-k IM (figure 6), ce qui confirme la pertinence du classement."))
    story.append(fig("06_mi_vs_shap.png", 12, "Figure 6 — Importance normalisée : IM (univariée) vs |SHAP| moyen (multivariée)."))

    story.append(P("4. Modélisation et architectures", H2))
    story.append(P("4.1 Modèle séquentiel temporel : LSTM (obligatoire)", H3))
    lp = S["lstm_params"]
    story.append(P(
        "<b>Justification.</b> Le LSTM, grâce à ses portes d'entrée, d'oubli et de sortie, modélise des dépendances à court et "
        "moyen terme dans une séquence en évitant l'évanouissement du gradient. Dans un IDS, une attaque se manifeste "
        "comme une dynamique (rafale de SYN, balayage de ports, enchaînement de commandes) plutôt que comme un flux isolé."))
    story.append(P(
        "<b>Mise en forme des données.</b> Les entrées sont restructurées en tenseurs tridimensionnels "
        f"(échantillons, pas de temps, caractéristiques) = (n, {lp['timesteps']}, {k}) pour le jeu réduit et (n, 1, {nfeat}) pour le "
        "jeu complet (fonction <font name='DV'>to_sequences</font>, qui supporte aussi T &gt; 1). <b>Choix critique :</b> l'audit "
        f"a montré que l'ordre du fichier est trié par classe (prédiction triviale à {pct(A['previous_row_label_acc'],1)} avec la ligne "
        "précédente) et la partition officielle ne contient plus d'horodatage. Construire des fenêtres glissantes de "
        "flux consécutifs produirait donc une fuite massive (le modèle verrait les labels voisins). Nous utilisons T = 1 ; "
        "la dimension temporelle est apportée par les attributs de fenêtre d'UNSW-NB15 (<i>ct_srv_src, ct_dst_ltm, "
        "ct_src_ltm, ct_dst_src_ltm</i>…), qui comptent les connexions similaires parmi les 100 dernières, et par les "
        "statistiques intra-flux (inter-arrivées, gigue). Avec les CSV complets horodatés, il suffirait de trier par "
        "<i>stime</i> et de regrouper par hôte pour passer à T &gt; 1 sans fuite."))
    story.append(table([["Couche / paramètre", "Valeur", "Rôle"],
                        ["Entrée", f"(T = {lp['timesteps']}, {k} attributs)", "Tenseur 3D (échantillons, pas de temps, caractéristiques)"],
                        ["LSTM 1", f"{lp['units'][0]} unités, return_sequences=True", "Extraction des dépendances, transmet la séquence"],
                        ["Dropout", f"{lp['dropout']}", "Régularisation"],
                        ["LSTM 2", f"{lp['units'][1]} unités", "Résumé de la séquence"],
                        ["Dropout", f"{lp['dropout']}", "Régularisation"],
                        ["Dense", f"{lp['dense']} ReLU → 1 sigmoïde", "Probabilité d'attaque"],
                        ["Optimiseur", f"Adam, lr = {lp['lr']}", "Descente de gradient adaptative"],
                        ["Perte", "Entropie croisée binaire pondérée", "Pondération balanced (déséquilibre)"],
                        ["Entraînement", f"batch {lp['batch_size']}, ≤ {lp['epochs']} époques, early stopping (patience {lp['patience']})", "Arrêt sur la perte de validation, meilleurs poids restaurés"],
                        ["Paramètres", f"{num(S['lstm_n_params']['réduit'])} (réduit) / {num(S['lstm_n_params']['complet'])} (complet)", "Taille du modèle"]],
                       [3.2, 5.6, 7.8]))
    story.append(P("Tableau 4 — Hyperparamètres du LSTM.", CAP))
    story.append(P("4.2 Modèles tabulaires comparatifs : Forêt Aléatoire et XGBoost", H3))
    story.append(P(
        "Conformément à la recommandation du sujet, la <b>Forêt Aléatoire</b> est le modèle tabulaire de référence : ensemble "
        "d'arbres décorrélés (bagging + sous-ensembles aléatoires d'attributs), robuste au bruit et insensible aux échelles "
        "et aux non-linéarités. <b>XGBoost</b> (boosting de gradient) est ajouté comme second point de comparaison, car il "
        "représente l'état de l'art sur données tabulaires."))
    rp, xp = C.RF_PARAMS, C.XGB_PARAMS
    story.append(table([["Modèle", "Hyperparamètre", "Valeur", "Justification"],
                        ["Random Forest", "n_estimators", rp["n_estimators"], "Variance stabilisée au-delà de ~200 arbres"],
                        ["", "max_depth", rp["max_depth"], "Limite le sur-apprentissage et la taille mémoire"],
                        ["", "max_features", rp["max_features"], "Décorrélation des arbres"],
                        ["", "class_weight", rp["class_weight"], "Pénalisation par coût, recalculée par bootstrap"],
                        ["XGBoost", "n_estimators", xp["n_estimators"], "Nombre d'itérations de boosting"],
                        ["", "max_depth", xp["max_depth"], "Interactions d'ordre ≤ 8"],
                        ["", "learning_rate", xp["learning_rate"], "Compromis vitesse / généralisation"],
                        ["", "subsample / colsample", f"{xp['subsample']} / {xp['colsample_bytree']}", "Régularisation stochastique"],
                        ["", "scale_pos_weight", "n_neg / n_pos", "Pénalisation par coût"],
                        ["", "tree_method", xp["tree_method"], "Histogrammes : entraînement rapide sur CPU"]],
                       [2.8, 3.4, 2.8, 7.6]))
    story.append(P("Tableau 5 — Hyperparamètres des modèles tabulaires.", CAP))
    story.append(PageBreak())

    # =========================================================== LIVRABLE 2
    story.append(P("Livrable 2 — Résultats, Analyse Comparative et Discussion", H1))
    story.append(P("1. Protocole d'évaluation et métriques", H2))
    story.append(P(
        f"Tous les modèles sont évalués une seule fois sur le même test stratifié ({num(SP['test'])} flux : {num(n_test_normal)} normaux, "
        f"{num(n_test_attack)} attaques), au seuil 0,5. La classe positive est « attaque ». L'exactitude seule est trompeuse en "
        "détection d'intrusions : sur la partition brute, prédire systématiquement « attaque » donnerait déjà "
        f"{pct(A['majority_baseline_acc'],1)}. Nous rapportons donc :"))
    story += bullets([
        "la <b>matrice de confusion complète</b> : TP (attaque détectée), FP (fausse alerte), TN, FN (intrusion manquée) ;",
        "la <b>précision</b> = TP / (TP + FP), capacité à éviter les fausses alertes opérationnelles ;",
        "le <b>rappel</b> (sensibilité) = TP / (TP + FN), capacité à détecter effectivement les intrusions ;",
        "le <b>F1</b> (moyenne harmonique précision/rappel) par classe, <b>macro</b> (moyenne non pondérée des classes) et <b>pondéré</b> ;",
        "en complément : ROC-AUC, PR-AUC, taux de fausses alertes FP/(FP+TN), temps d'entraînement, latence et taille mémoire."])

    story.append(P("2. Présentation comparative des performances", H2))
    story.append(fig("08_confusion_matrices.png", 16,
                     f"Figure 7 — Matrices de confusion sur le test (jeu réduit, {k} attributs). Pourcentages par ligne."))
    hdr = ["Modèle", "Jeu", "Classe", "Précision", "Rappel", "F1"]
    rows = [hdr]
    for m in ["Random Forest", "XGBoost", "LSTM"]:
        for f in ["complet", "réduit"]:
            x = r(m, f)
            rows.append([m, f"{f} ({int(x.n_features)})", "Normal", pct(x.precision_normal), pct(x.recall_normal), pct(x.f1_normal)])
            rows.append(["", "", "Attaque", pct(x.precision_attack), pct(x.recall_attack), pct(x.f1_attack)])
    story.append(table(rows, [3.2, 2.6, 2.0, 2.6, 2.6, 2.6]))
    story.append(P("Tableau 6 — Métriques par classe sur le test.", CAP))
    rows = [["Modèle", "Jeu", "F1 macro", "F1 pondéré", "ROC-AUC", "PR-AUC", "TP", "FP", "TN", "FN"]]
    for m in ["Random Forest", "XGBoost", "LSTM"]:
        for f in ["complet", "réduit"]:
            x = r(m, f)
            rows.append([m, f, pct(x.f1_macro), pct(x.f1_weighted), f"{x.roc_auc:.4f}", f"{x.pr_auc:.4f}",
                         num(x.TP), num(x.FP), num(x.TN), num(x.FN)])
    story.append(table(rows, [2.7, 1.5, 1.7, 1.8, 1.6, 1.6, 1.3, 1.2, 1.3, 1.2], font=7.4))
    story.append(P("Tableau 7 — Synthèse globale.", CAP))
    story.append(fig("11_roc_pr.png", 15, "Figure 8 — Courbes ROC (FPR en échelle log) et Précision-Rappel, jeu réduit."))
    story.append(P(
        f"<b>Lecture.</b> Les deux modèles à arbres sont très proches (F1 macro {pct(rf.f1_macro)} pour la RF, {pct(xg.f1_macro)} "
        f"pour XGBoost) et dominent le LSTM en F1 macro ({pct(ls.f1_macro)}) et en AUC. Le LSTM adopte cependant un "
        f"comportement plus « paranoïaque » : il manque près de deux fois moins d'intrusions ({num(ls.FN)} FN contre {num(rf.FN)} "
        f"pour la RF) mais génère {num(ls.FP)} fausses alertes (taux {pct(ls.false_alarm_rate,1)} contre {pct(rf.false_alarm_rate,1)}). "
        "Le score global ne suffit donc pas à départager les modèles : le choix dépend du coût relatif des erreurs (§3)."))

    story.append(P("Jeu complet versus sous-ensemble réduit", H3))
    rows = [["Modèle", "Attributs", "F1 macro", "Rappel att.", "Entraînement", "Latence lot (µs/flux)", "Latence unitaire (ms)", "Taille"]]
    for m in ["Random Forest", "XGBoost", "LSTM"]:
        for f in ["complet", "réduit"]:
            x = r(m, f)
            size = f"{x.size_kb/1024:.1f} Mo" if x.size_kb > 1024 else f"{x.size_kb:.0f} Ko"
            rows.append([m, int(x.n_features), pct(x.f1_macro), pct(x.recall_attack), f"{x.train_time_s:.1f} s",
                         f"{x.latency_us:.1f}", f"{x.single_flow_ms:.2f}", size])
    story.append(table(rows, [2.7, 1.6, 1.8, 1.8, 2.0, 2.4, 2.3, 1.9], font=7.4))
    story.append(P("Tableau 8 — Coût de calcul (CPU 2 cœurs). Latence lot : scoring vectorisé du test complet ; "
                   "latence unitaire : médiane sur 200 flux scorés un par un (capteur temps réel, RF mono-thread).", CAP))
    story.append(fig("09_comparison.png", 16, "Figure 9 — Jeu complet (gris) vs réduit (bleu) : F1 macro, rappel attaque, latence unitaire."))
    story.append(P(
        f"La sélection par IM divise le nombre de variables par {nfeat/k:.1f} ({nfeat} → {k}) pour une perte de F1 macro de "
        f"{100*(rff.f1_macro-rf.f1_macro):.2f} point (RF) et {100*(xgf.f1_macro-xg.f1_macro):.2f} point (XGBoost). Pour le "
        f"LSTM, la perte de F1 macro ({100*(lsf.f1_macro-ls.f1_macro):.2f} point) s'accompagne d'un <i>gain</i> de rappel "
        f"(+{100*(ls.recall_attack-lsf.recall_attack):.2f} points). Le gain de temps d'inférence est faible ici car les modèles "
        f"sont déjà rapides ; l'intérêt principal de la réduction est opérationnel : {nfeat - k} variables de moins à "
        f"extraire en temps réel par la sonde (Argus/Zeek), des modèles plus petits (LSTM : "
        f"{num(S['lstm_n_params']['complet'])} → {num(S['lstm_n_params']['réduit'])} paramètres) et des alertes plus "
        "explicables pour l'analyste."))
    story.append(fig("10_per_category.png", 15, "Figure 10 — Taux de détection par famille (spécificité pour « Normal »)."))
    worst = PC.drop(index="Normal").min(axis=0)
    story.append(P(
        f"<b>Par famille</b>, les attaques volumétriques ou très typées (Generic, DoS, Exploits, Reconnaissance, Backdoor, "
        f"Worms) sont détectées à plus de 99 % par les trois modèles, y compris la famille rare Worms "
        f"({SP['test_cat']['Worms']} flux de test), ce qui valide la stratification et la pondération des classes. "
        f"Les faiblesses se concentrent sur <b>Analysis</b> (RF {pct(PC.loc['Analysis','Random Forest'],1)}, XGBoost "
        f"{pct(PC.loc['Analysis','XGBoost'],1)}, LSTM {pct(PC.loc['Analysis','LSTM'],1)}) et <b>Fuzzers</b> (RF "
        f"{pct(PC.loc['Fuzzers','Random Forest'],1)}, LSTM {pct(PC.loc['Fuzzers','LSTM'],1)}), dont les flux ressemblent à du trafic "
        "légitime (faibles volumes, sessions courtes). C'est précisément là que le LSTM, plus sensible, compense les modèles à arbres."))

    story.append(P("3. Discussion critique et analyse opérationnelle", H2))
    story.append(P("3.1 Coût relatif d'un faux négatif et d'un faux positif", H3))
    story.append(P(
        "Un <b>faux négatif</b> est une intrusion non détectée : l'attaquant poursuit sa progression (mouvement latéral, "
        "exfiltration, chiffrement), le temps de séjour augmente et le coût de remédiation devient sans commune mesure avec "
        "celui d'une alerte. Un <b>faux positif</b> consomme quelques minutes d'analyste ; isolé il est bon marché, mais en "
        "volume il provoque la <i>fatigue d'alerte</i> : les analystes saturent, finissent par ignorer des alertes et laissent "
        "passer de vraies attaques — un excès de FP finit donc lui-même par créer des FN. Nous modélisons ce compromis par "
        f"un coût <b>{C.COST_FN:.0f}·FN + {C.COST_FP:.0f}·FP</b> et faisons varier le seuil de décision."))
    story.append(fig("12_cost_threshold.png", 15.5, "Figure 11 — Coût opérationnel et arbitrage FN/FP selon le seuil (jeu réduit)."))
    rows = [["Modèle", "Seuil", "FN", "FP", "Coût", "Seuil optimal", "FN", "FP", "Coût", "Réduction"]]
    for m in ["Random Forest", "XGBoost", "LSTM"]:
        c = COST[m]
        rows.append([m, "0,50", num(c["default_FN"]), num(c["default_FP"]), num(c["default_cost"]),
                     f"{c['best_thr']:.2f}".replace(".", ","), num(c["best_FN"]), num(c["best_FP"]), num(c["best_cost"]),
                     f"−{100*(1-c['best_cost']/c['default_cost']):.0f} %"])
    story.append(table(rows, [2.7, 1.3, 1.3, 1.4, 1.6, 2.1, 1.2, 1.4, 1.6, 1.9], font=7.4))
    story.append(P(f"Tableau 9 — Coût {C.COST_FN:.0f}·FN + {C.COST_FP:.0f}·FP au seuil par défaut et au seuil optimal (test).", CAP))
    story.append(P(
        f"Au seuil 0,5, le LSTM a le coût le plus faible ({num(COST['LSTM']['default_cost'])}) grâce à son rappel élevé, alors "
        f"qu'il était dernier en F1 macro : le critère d'évaluation change le classement. Avec un seuil abaissé (≈ 0,03–0,06), "
        f"les trois modèles convergent vers ≈ 0 FN au prix d'environ {num(COST['XGBoost']['best_FP'])} fausses alertes "
        f"({pct(COST['XGBoost']['best_FP']/n_test_normal,0)} du trafic normal), ce qui serait ingérable dans un SOC. En pratique "
        "nous recommandons une <b>détection à deux niveaux</b> : un seuil bas pour journaliser et corréler (SIEM), un seuil "
        "plus élevé pour lever une alerte humaine, et un ajustement du seuil sur des données de validation récentes du réseau "
        "cible — jamais sur le test."))
    story.append(P("3.2 Légèreté d'exécution : modèle tabulaire vs LSTM", H3))
    story.append(P(
        f"<b>Entraînement.</b> XGBoost s'entraîne en {xg.train_time_s:.1f} s, la RF en {rf.train_time_s:.1f} s et le LSTM en "
        f"{ls.train_time_s:.1f} s ({int(ls.epochs)} époques) sur le même CPU : la récurrence impose un calcul séquentiel "
        "porte par porte, plusieurs passes sur les données et un réglage plus délicat (taux d'apprentissage, early stopping). "
        f"<b>Inférence unitaire</b> (cas d'un capteur temps réel) : XGBoost répond en {xg.single_flow_ms:.2f} ms, "
        f"soit plus de {int(min(ls.single_flow_ms, rf.single_flow_ms)/xg.single_flow_ms)//10*10} fois plus vite que le LSTM ({ls.single_flow_ms:.1f} ms, surcoût du "
        f"graphe TensorFlow) et que la RF ({rf.single_flow_ms:.1f} ms pour parcourir {C.RF_PARAMS['n_estimators']} arbres profonds). "
        f"<b>En lot</b>, les écarts se resserrent (XGBoost {xg.latency_us:.1f} µs, LSTM {ls.latency_us:.1f} µs, RF {rf.latency_us:.1f} µs "
        f"par flux), le LSTM à T = 1 se réduisant à quelques produits matriciels vectorisés. <b>Mémoire</b> : le LSTM est le plus "
        f"compact ({ls.size_kb:.0f} Ko) devant XGBoost ({xg.size_kb/1024:.1f} Mo) ; la RF à arbres profonds atteint "
        f"{rf.size_kb/1024:.0f} Mo, ce qui pénalise son déploiement embarqué (un élagage ou max_depth plus faible la réduirait)."))
    story.append(P(
        "<b>Bilan.</b> Le modèle tabulaire boosté offre le meilleur compromis précision / légèreté / simplicité et constitue "
        "le choix de production naturel pour un flux continu. Le LSTM n'est pas supérieur sur des flux pris isolément, mais "
        "il apporte une détection complémentaire (Fuzzers, Analysis, rappel global) et deviendrait pleinement pertinent avec "
        "de vraies séquences temporelles (T &gt; 1). Une architecture hybride — XGBoost en première ligne, LSTM en second avis "
        "sur les flux suspects — combinerait les deux forces."))
    story.append(P("3.3 Limites et perspectives", H3))
    story += bullets([
        "Évaluation intra-jeu : les performances sur un autre réseau seraient plus faibles (dérive de distribution) ; une "
        "validation croisée inter-jeux (entraînement UNSW-NB15, test CIC-IDS2017) serait l'étape suivante.",
        "Après suppression des artefacts de banc d'essai, nos scores (≈ 93 % F1 macro) sont inférieurs aux 98–99 % souvent "
        "publiés sur UNSW-NB15 : cet écart correspond précisément à la fuite d'information évitée.",
        "Séquences réelles : reconstruire l'ordre chronologique à partir des CSV horodatés (stime) pour exploiter un LSTM à T &gt; 1 "
        "par hôte, sans fuite.",
        "Classification multiclasse des familles et détection d'attaques inconnues (zéro-day) par approche non supervisée."])
    story.append(P("Conclusion", H2))
    story.append(P(
        f"Nous avons construit un IDS complet et reproductible en mettant l'accent sur la rigueur méthodologique : sondes de "
        f"fuite chiffrées, déduplication avant découpage, statistiques ajustées sur l'entraînement seul, sélection par IM "
        f"validée par SHAP ({nfeat} → {k} attributs) et évaluation orientée sécurité. XGBoost et la Forêt Aléatoire atteignent "
        f"≈ 93 % de F1 macro ; le LSTM détecte {pct(ls.recall_attack,1)} des intrusions et minimise le coût opérationnel au seuil "
        "par défaut. Le choix final relève d'une politique SOC explicite sur le coût des erreurs, que l'ajustement du seuil "
        "permet de mettre en œuvre."))
    story.append(P("Annexe — Reproductibilité", H2))
    story.append(P(f"Code source : <link href='{REPO}' color='#2563eb'>{REPO}</link>"))
    code = ParagraphStyle("code", parent=SMALL, fontName="DV", fontSize=7.6, leading=10, backColor=LIGHT,
                          borderPadding=6, leftIndent=6, rightIndent=6)
    story.append(P("git clone " + REPO + "<br/>cd ids-ml-unsw-nb15 &amp;&amp; pip install -r requirements.txt<br/>"
                   "bash scripts/download_data.sh      # UNSW_NB15_training-set.csv<br/>"
                   "python scripts/run_pipeline.py     # résultats + figures (≈ 4 min CPU)<br/>"
                   "python scripts/build_report.py     # régénère ce PDF<br/>pytest -q                          # tests anti-fuite", code))
    story.append(Spacer(1, 8))
    story.append(P("Référence : N. Moustafa et J. Slay, « UNSW-NB15: a comprehensive data set for network intrusion detection "
                   "systems », MilCIS, IEEE, 2015.", SMALL))

    merged, i = [], 0
    while i < len(story):
        f = story[i]
        if (isinstance(f, Table) and len(f._cellvalues) <= 14 and i + 1 < len(story)
                and isinstance(story[i + 1], Paragraph) and story[i + 1].style.name == "cap"):
            merged.append(KeepTogether([f, story[i + 1]])); i += 2; continue
        merged.append(f); i += 1
    story = merged
    flow = []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name in ("h2", "h3"):
            flow.append(CondPageBreak((5.5 if f.style.name == "h2" else 4) * cm))
        flow.append(f)
    story = flow
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = Doc(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
              title="Système IDS par apprentissage automatique — Omar Med Vall (C22452)", author=AUTHOR,
              subject="IA et Cybersécurité — Projet de fin de semestre")
    doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
    print("PDF ->", OUT)


if __name__ == "__main__":
    build()
