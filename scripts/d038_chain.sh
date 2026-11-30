#!/usr/bin/env bash
# D-038: controlled rerun, model order Qwen r1, Gemma r1, Gemma r2, Qwen r2 (one GPU job at a time; resumable).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d038.log
for c in qwen3-4b_r1 gemma-4-e4b_r1 gemma-4-e4b_r2 qwen3-4b_r2; do
  echo "[$(date -Is)] start $c" >> "$LOG"
  bash scripts/sweep.sh "configs/tokvspec_$c.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED $c" >> "$LOG"
done
echo "[$(date -Is)] d038 done" >> "$LOG"
