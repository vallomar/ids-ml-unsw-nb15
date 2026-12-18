"""Central configuration for the IDS pipeline (paths, seeds, hyper-parameters)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "UNSW_NB15_training-set.csv"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"

SEED = 42
TEST_SIZE = 0.20          # strict 80/20 stratified split
VAL_SIZE = 0.15           # validation carved out of TRAIN only (k selection, early stopping)

TARGET = "label"          # 0 = normal, 1 = attack
CATEGORY = "attack_cat"   # used ONLY for stratification and per-attack analysis

# --- Data-leakage control -------------------------------------------------
# Contextual identifiers: present in the full UNSW-NB15 / CIC-IDS2017 exports.
# Dropped defensively if they exist (IPs, fixed ports, precise timestamps, Flow ID).
IDENTIFIER_COLS = [
    "id", "srcip", "sport", "dstip", "dsport", "stime", "ltime",
    "Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp",
]
# Test-bed artefacts: TTL values identify the attacking hosts of the UNSW cyber-range
# (sttl=31 -> 100% normal, sttl=254 -> 90% attack) and TCP initial sequence
# numbers are random per-connection identifiers. They would let a model learn
# "which machine" instead of "which behaviour".
ARTEFACT_COLS = ["sttl", "dttl", "ct_state_ttl", "stcpb", "dtcpb"]
# Target leakage: the attack category is a finer version of the label.
TARGET_LEAK_COLS = [CATEGORY]

CATEGORICAL_COLS = ["proto", "service", "state"]
TOP_K_CATEGORIES = {"proto": 8, "service": 10, "state": 5}

# --- Models ------------------------------------------------------------------
RF_PARAMS = dict(n_estimators=300, max_depth=30, min_samples_leaf=1,
                 max_features="sqrt", class_weight="balanced_subsample",
                 n_jobs=-1, random_state=SEED)
XGB_PARAMS = dict(n_estimators=400, max_depth=8, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                  eval_metric="logloss", n_jobs=-1, random_state=SEED)
LSTM_PARAMS = dict(timesteps=1, units=(64, 32), dropout=0.3, dense=32,
                   lr=1e-3, batch_size=512, epochs=40, patience=5)

# Operational cost model for the SOC discussion: a missed intrusion (FN)
# is assumed to cost 10x more than a false alarm (FP).
COST_FN = 10.0
COST_FP = 1.0
