#!/usr/bin/env bash
# D-044: build the OpenHathi swap (CPU), tokens per word (CPU), cross-family capacity, then the ABBA swap test.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d044.log
echo "[$(date -Is)] start swap build" >> "$LOG"
~/.cache/indicspec/venv-train/bin/python scripts/d044_swap.py >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED swap build" >> "$LOG"
echo "[$(date -Is)] start fertility" >> "$LOG"
PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/d044_fertility.py --out results/tables/d044_tokens_per_word.json >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED fertility" >> "$LOG"
for m in qwen3-4b qwen3-8b qwen2.5-7b gemma-4-e4b navarasa-7b openhathi-7b tamil-llama-7b sarvam-1; do
  echo "[$(date -Is)] start xfam $m" >> "$LOG"
  bash scripts/sweep.sh "configs/xfam_d044_$m.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED xfam $m" >> "$LOG"
done
for c in openhathi-7b_r1 openhathi-7b-swap_r1 openhathi-7b-swap_r2 openhathi-7b_r2; do
  echo "[$(date -Is)] start tokswap $c" >> "$LOG"
  bash scripts/sweep.sh "configs/tokswap_d044_$c.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED tokswap $c" >> "$LOG"
done
echo "[$(date -Is)] d044 done" >> "$LOG"
