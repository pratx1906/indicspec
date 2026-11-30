#!/usr/bin/env bash
# D-039: wait for the D-038 rerun to finish, then run the governor test (one GPU job at a time).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d039.log
until grep -q "d038 done" ~/.cache/indicspec/logs/d038.log 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] d039 start" >> "$LOG"
bash scripts/sweep.sh configs/govern_d039_vllm_4b.yaml >> "$LOG" 2>&1 || echo "[$(date -Is)] d039 FAILED" >> "$LOG"
echo "[$(date -Is)] d039 done" >> "$LOG"
