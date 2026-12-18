#!/usr/bin/env bash
# Downloads the official UNSW-NB15 partition "UNSW_NB15_training-set.csv"
# (175 341 flows, 45 columns) into data/.
# Official source (free academic use): https://research.unsw.edu.au/projects/unsw-nb15-dataset
# If the mirror below is unavailable, download the file manually from the official page.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
URL="https://raw.githubusercontent.com/Ausommet/PacketGuard/main/Test-Files/UNSW_NB15_training-set.csv"
curl -fL "$URL" -o data/UNSW_NB15_training-set.csv
python3 - <<'PY'
import pandas as pd
df = pd.read_csv("data/UNSW_NB15_training-set.csv")
assert df.shape == (175341, 45), df.shape
print("OK:", df.shape)
PY
