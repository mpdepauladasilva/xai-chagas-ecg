#!/usr/bin/env bash
# Usage: wait_and_analyze.sh <n_exams> <out_dir>  — waits until n per-exam results exist, then runs the analysis.
cd "$(dirname "$0")/.."
N=${1:-80}; OUT=${2:-results}
until [ "$(ls results/xai/per_exam 2>/dev/null | grep -c json)" -ge "$N" ]; do sleep 20; done
.venv/bin/python scripts/04_analyze.py --out "$OUT" > "logs/analyze_$(basename "$OUT").log" 2>&1
echo "analysis done: $(ls results/xai/per_exam | grep -c json) exams -> $OUT"
