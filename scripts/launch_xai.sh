#!/usr/bin/env bash
# Runs the main experiment in N shards (default: 2 processes on GPU 0) and waits.
cd "$(dirname "$0")/.."
mkdir -p logs
N=${N_SHARDS:-1}
DEVS=(${DEVICES:-cuda:0})
for i in $(seq 0 $((N - 1))); do
  .venv/bin/python scripts/03_run_xai.py --device ${DEVS[$i]} --shard $i --n_shards $N > logs/xai_shard$i.log 2>&1 &
done
wait
echo ALL_SHARDS_DONE
