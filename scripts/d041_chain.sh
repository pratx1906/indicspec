#!/usr/bin/env bash
# D-041: capacity curves pass 2 (Gemma first, six languages, up to 96 users), then Poisson arrivals.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d041.log
for c in capacity_d041_gemma-4-e4b capacity_d041_qwen3-4b \
         poisson_d041_gemma-4-e4b_r0.5 poisson_d041_gemma-4-e4b_r1 poisson_d041_gemma-4-e4b_r2 \
         poisson_d041_qwen3-4b_r0.5 poisson_d041_qwen3-4b_r1 poisson_d041_qwen3-4b_r2; do
  echo "[$(date -Is)] start $c" >> "$LOG"
  bash scripts/sweep.sh "configs/$c.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED $c" >> "$LOG"
done
echo "[$(date -Is)] d041 done" >> "$LOG"
