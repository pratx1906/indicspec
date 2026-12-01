#!/usr/bin/env bash
# D-040: after the capacity sweep, build the curves table, then run the live router test (one GPU job at a time).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d040.log
until grep -q "d040 done" "$LOG" 2>/dev/null; do sleep 60; done
PYTHONPATH=src ~/.cache/indicspec/venv-cpu/bin/python -m indicspec.analysis.capacity_curves "capacity_d040_*" \
  --out results/tables/d040_capacity.json >> "$LOG" 2>&1
echo "[$(date -Is)] curves built; proxy test start" >> "$LOG"
PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/d040_proxy_test.py \
  --curves results/tables/d040_capacity.json --out results/tables/d040_proxy_test.json >> "$LOG" 2>&1 \
  || echo "[$(date -Is)] proxy test FAILED" >> "$LOG"
echo "[$(date -Is)] d040 proxy done" >> "$LOG"
