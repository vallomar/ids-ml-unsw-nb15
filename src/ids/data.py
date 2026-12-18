"""Data loading, integrity audit and leakage control."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from . import config as C

# Network interpretation of every UNSW-NB15 attribute (data dictionary).
FEATURE_DICTIONARY = {
    "id": ("Identifiant", "Numéro de ligne de l'export (aucune sémantique réseau)"),
    "dur": ("Numérique continu", "Durée totale du flux (s)"),
    "proto": ("Catégoriel", "Protocole de transport/réseau (tcp, udp, ...)"),
    "service": ("Catégoriel", "Service applicatif (http, dns, ftp, '-' = aucun)"),
    "state": ("Catégoriel", "État de la connexion / flags TCP résumés (FIN, INT, CON, REQ, RST)"),
    "spkts": ("Numérique discret", "Nombre de paquets source -> destination"),
    "dpkts": ("Numérique discret", "Nombre de paquets destination -> source"),
    "sbytes": ("Numérique discret", "Volume d'octets source -> destination"),
    "dbytes": ("Numérique discret", "Volume d'octets destination -> source"),
    "rate": ("Numérique continu", "Débit en paquets par seconde"),
    "sttl": ("Numérique discret", "TTL IP source -> destination"),
    "dttl": ("Numérique discret", "TTL IP destination -> source"),
    "sload": ("Numérique continu", "Charge source (bits/s)"),
    "dload": ("Numérique continu", "Charge destination (bits/s)"),
    "sloss": ("Numérique discret", "Paquets source retransmis ou perdus"),
    "dloss": ("Numérique discret", "Paquets destination retransmis ou perdus"),
    "sinpkt": ("Numérique continu", "Temps moyen d'inter-arrivée des paquets source (ms)"),
    "dinpkt": ("Numérique continu", "Temps moyen d'inter-arrivée des paquets destination (ms)"),
    "sjit": ("Numérique continu", "Gigue (jitter) source (ms)"),
    "djit": ("Numérique continu", "Gigue (jitter) destination (ms)"),
    "swin": ("Numérique discret", "Fenêtre TCP annoncée par la source"),
    "stcpb": ("Numérique discret", "Numéro de séquence TCP initial source"),
    "dtcpb": ("Numérique discret", "Numéro de séquence TCP initial destination"),
    "dwin": ("Numérique discret", "Fenêtre TCP annoncée par la destination"),
    "tcprtt": ("Numérique continu", "RTT d'établissement TCP (synack + ackdat)"),
    "synack": ("Numérique continu", "Délai SYN -> SYN/ACK"),
    "ackdat": ("Numérique continu", "Délai SYN/ACK -> ACK"),
    "smean": ("Numérique continu", "Taille moyenne des paquets source (octets)"),
    "dmean": ("Numérique continu", "Taille moyenne des paquets destination (octets)"),
    "trans_depth": ("Numérique discret", "Profondeur du pipeline de transactions HTTP"),
    "response_body_len": ("Numérique discret", "Taille du corps des réponses HTTP"),
    "ct_srv_src": ("Numérique discret", "Nb connexions même service & même source (100 dernières)"),
    "ct_state_ttl": ("Numérique discret", "Code dérivé de l'état et des plages de TTL"),
    "ct_dst_ltm": ("Numérique discret", "Nb connexions vers la même destination (100 dernières)"),
    "ct_src_dport_ltm": ("Numérique discret", "Nb connexions même source & même port destination"),
    "ct_dst_sport_ltm": ("Numérique discret", "Nb connexions même destination & même port source"),
    "ct_dst_src_ltm": ("Numérique discret", "Nb connexions même couple source/destination"),
    "is_ftp_login": ("Binaire", "Session FTP authentifiée (1/0)"),
    "ct_ftp_cmd": ("Numérique discret", "Nombre de commandes FTP dans la session"),
    "ct_flw_http_mthd": ("Numérique discret", "Nombre de méthodes HTTP (GET/POST) dans le flux"),
    "ct_src_ltm": ("Numérique discret", "Nb connexions depuis la même source (100 dernières)"),
    "ct_srv_dst": ("Numérique discret", "Nb connexions même service & même destination"),
    "is_sm_ips_ports": ("Binaire", "IP et ports source/destination identiques (1/0)"),
    "attack_cat": ("Catégoriel (cible fine)", "Catégorie d'attaque (Normal + 9 familles)"),
    "label": ("Binaire (cible)", "0 = trafic normal, 1 = attaque"),
}


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def dictionary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        typ, meaning = FEATURE_DICTIONARY.get(col, ("?", "?"))
        if col in C.IDENTIFIER_COLS:
            decision = "Supprimé (identifiant)"
        elif col in C.ARTEFACT_COLS:
            decision = "Supprimé (artefact banc d'essai)"
        elif col in C.TARGET_LEAK_COLS:
            decision = "Exclu des X (stratification/analyse)"
        elif col == C.TARGET:
            decision = "Cible"
        else:
            decision = "Conservé"
        rows.append(dict(attribut=col, type=typ, interpretation=meaning,
                         n_uniques=int(df[col].nunique()), decision=decision))
    return pd.DataFrame(rows)


def _single_feature_cv(x: pd.Series, y: pd.Series) -> float:
    """Accuracy reached by a shallow tree using ONE column (leakage probe)."""
    clf = DecisionTreeClassifier(max_depth=4, random_state=C.SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    return float(cross_val_score(clf, x.to_frame(), y, cv=cv, scoring="accuracy").mean())


def audit(df: pd.DataFrame) -> dict:
    """Integrity audit: missing/inf values, duplicates, constants, leakage probes."""
    num = df.select_dtypes("number")
    feat_cols = [c for c in df.columns if c not in ("id", C.TARGET, C.CATEGORY)]
    dup_exact = int(df.duplicated(subset=[c for c in df.columns if c != "id"]).sum())
    feat_dup = df.duplicated(subset=feat_cols, keep=False)
    conflicting = df[feat_dup].groupby(feat_cols, observed=True)[C.TARGET].nunique()
    n_conflict_groups = int((conflicting > 1).sum())
    y = df[C.TARGET]
    majority = float(max(y.mean(), 1 - y.mean()))
    prev_row_acc = float((y.shift(1) == y).iloc[1:].mean())
    rep = dict(
        n_rows=int(len(df)), n_cols=int(df.shape[1]),
        missing_values=int(df.isna().sum().sum()),
        infinite_values=int(np.isinf(num).sum().sum()),
        negative_values=int((num.drop(columns=["id", C.TARGET], errors="ignore") < 0).sum().sum()),
        constant_columns=[c for c in df.columns if df[c].nunique() <= 1],
        exact_duplicates=dup_exact,
        conflicting_duplicate_groups=n_conflict_groups,
        label_counts=df[C.TARGET].value_counts().sort_index().to_dict(),
        category_counts=df[C.CATEGORY].value_counts().to_dict(),
        majority_baseline_acc=majority,
        label_changes_in_file_order=int((y.diff() != 0).sum()),
        previous_row_label_acc=prev_row_acc,
        leakage_probe_acc={c: _single_feature_cv(df[c], y)
                           for c in ["id", "sttl", "dttl", "ct_state_ttl", "stcpb"] if c in df},
    )
    return rep


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Leakage removal + deduplication. Returns cleaned frame and a log."""
    log = {"rows_in": int(len(df))}
    drop = [c for c in C.IDENTIFIER_COLS + C.ARTEFACT_COLS if c in df.columns]
    df = df.drop(columns=drop)
    log["dropped_columns"] = drop
    feat_cols = [c for c in df.columns if c not in (C.TARGET, C.CATEGORY)]
    # 1) exact duplicates (same features AND same label): keep one copy, otherwise
    #    copies end up both in train and test and inflate the scores.
    before = len(df)
    df = df.drop_duplicates(subset=feat_cols + [C.TARGET])
    log["exact_duplicates_removed"] = int(before - len(df))
    # 2) ambiguous duplicates: identical features with different labels -> no
    #    learnable signal, removed entirely.
    amb = df.duplicated(subset=feat_cols, keep=False)
    log["ambiguous_rows_removed"] = int(amb.sum())
    df = df[~amb]
    # 3) categorical hygiene
    for c in C.CATEGORICAL_COLS:
        df[c] = df[c].astype(str).str.strip().str.lower().replace({"-": "none"})
    log["rows_out"] = int(len(df))
    log["label_counts_out"] = df[C.TARGET].value_counts().sort_index().to_dict()
    log["category_counts_out"] = df[C.CATEGORY].value_counts().to_dict()
    return df.reset_index(drop=True), log


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    """IQR outlier share per numeric feature, split by class (attacks ARE outliers)."""
    num_cols = [c for c in df.select_dtypes("number").columns if c != C.TARGET]
    rows = []
    for c in num_cols:
        q1, q3 = df[c].quantile([.25, .75])
        iqr = q3 - q1
        out = (df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)
        rows.append(dict(feature=c, outlier_pct=100 * out.mean(),
                         outlier_pct_normal=100 * out[df[C.TARGET] == 0].mean(),
                         outlier_pct_attack=100 * out[df[C.TARGET] == 1].mean(),
                         skewness=float(df[c].skew())))
    return pd.DataFrame(rows).sort_values("outlier_pct", ascending=False)
