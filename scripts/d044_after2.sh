#!/usr/bin/env bash
# D-044: Tamil-LLaMA after the Qwen3-4B clean rerun (its first attempt failed on the tokenizer). RAM-guarded.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d044.log
until grep -q "d044 rerun done" "$LOG" 2>/dev/null; do sleep 60; done
echo $$ > ~/.cache/indicspec/chain.pid
trap 'rm -f ~/.cache/indicspec/chain.pid' EXIT
bash scripts/mem_guard.sh &
echo "[$(date -Is)] start xfam tamil-llama-7b (retry)" >> "$LOG"
bash scripts/sweep.sh configs/xfam_d044_tamil-llama-7b.yaml >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED xfam tamil-llama-7b retry" >> "$LOG"
echo "[$(date -Is)] d044 all done" >> "$LOG"
