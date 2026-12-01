#!/usr/bin/env bash
# D-043: saturating Poisson arrivals (Gemma first, then Qwen3-4B + copier).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d043.log
for m in gemma-4-e4b qwen3-4b; do for r in 4 8 12; do
  echo "[$(date -Is)] start $m r$r" >> "$LOG"
  bash scripts/sweep.sh "configs/poisson_d043_${m}_r$r.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED $m r$r" >> "$LOG"
done; done
echo "[$(date -Is)] d043 done" >> "$LOG"
