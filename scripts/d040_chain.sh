#!/usr/bin/env bash
# D-040: capacity curves, Qwen3-4B then Gemma 4 E4B (one GPU job at a time; resumable).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d040.log
for m in qwen3-4b gemma-4-e4b; do
  echo "[$(date -Is)] start $m" >> "$LOG"
  bash scripts/sweep.sh "configs/capacity_d040_$m.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED $m" >> "$LOG"
done
echo "[$(date -Is)] d040 done" >> "$LOG"
