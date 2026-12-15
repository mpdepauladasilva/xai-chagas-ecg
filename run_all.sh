#!/usr/bin/env bash
# Full reproduction. Requires the CODE-15% WFDB records (PhysioNet 2025 format) and the labels CSVs.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p external/src external/zenodo_7371624 logs

# 1) original code (architecture) and pre-trained ensemble (Jidling et al., 2023)
[ -d external/src/ecg-chagas ] || git clone --depth 1 https://github.com/carji475/ecg-chagas.git external/src/ecg-chagas
if [ ! -f external/zenodo_7371624/models.zip ]; then
  curl -L -o external/zenodo_7371624/models.zip https://zenodo.org/api/records/7371624/files/models.zip/content
fi
[ -n "$(find external/zenodo_7371624 -name model.pth | head -1)" ] || $PY -I scripts/extract_weights.py  # MD5 check + extract

# 2) tests (synthetic + analytic case)
$PY -m pytest -q tests

# 3) patient selection -> 4) model verification -> 5) explanations on 2 GPUs -> 6) analysis
$PY scripts/01_select_sample.py
$PY scripts/02_verify_model.py --device cuda:0
bash scripts/launch_xai.sh   # 1 process per GPU (N_SHARDS=2 DEVICES="cuda:0 cuda:1" to use two GPUs)
$PY scripts/04_analyze.py
