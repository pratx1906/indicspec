#!/usr/bin/env bash
# D-042: after the D-041 chain, same model with two tokenizers (order original, swap, swap, original).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d041.log
until grep -q "d041 done" "$LOG" 2>/dev/null; do sleep 60; done
for c in qwen3-4b_r1 qwen3-4b-swap_r1 qwen3-4b-swap_r2 qwen3-4b_r2; do
  echo "[$(date -Is)] start tokswap $c" >> "$LOG"
  bash scripts/sweep.sh "configs/tokswap_d042_$c.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED tokswap $c" >> "$LOG"
done
echo "[$(date -Is)] d042 done" >> "$LOG"
