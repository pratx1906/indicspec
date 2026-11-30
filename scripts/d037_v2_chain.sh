#!/usr/bin/env bash
# D-037 Amendment 1 pilots: v2a (embeddings only), then v2b (plus low-rate adapters) unless STOP_B exists.
set -uo pipefail
export HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
PY=~/.cache/indicspec/venv-train/bin/python
LOG=~/.cache/indicspec/logs/d037_v2.log
cd "$REPO"
echo "[$(date -Is)] v2a start" >> "$LOG"
"$PY" scripts/d037_v2.py a 40 >> "$LOG" 2>&1 || echo "v2a FAILED" >> "$LOG"
if [ -f ~/.cache/indicspec/d037/STOP_B ]; then echo "[$(date -Is)] v2b skipped" >> "$LOG"; exit 0; fi
echo "[$(date -Is)] v2b start" >> "$LOG"
"$PY" scripts/d037_v2.py b 40 >> "$LOG" 2>&1 || echo "v2b FAILED" >> "$LOG"
echo "[$(date -Is)] v2 chain done" >> "$LOG"
