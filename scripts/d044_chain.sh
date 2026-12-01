#!/usr/bin/env bash
# D-044: build the OpenHathi swap (CPU), tokens per word (CPU), cross-family capacity, then the ABBA swap test.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d044.log
# RAM safety (after the 18:25 crash): PID file for the watchdogs; wait for >= 12 GB available before each model
echo $$ > ~/.cache/indicspec/chain.pid
trap 'rm -f ~/.cache/indicspec/chain.pid' EXIT
bash scripts/mem_guard.sh &
ram_ok() { for i in $(seq 60); do a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 12 ] && return 0; echo "[$(date -Is)] waiting for RAM (${a} GB available)" >> "$LOG"; sleep 10; done; return 1; }
# swap build and tokens per word already done (first attempt, 2026-12-01 18:17)
for m in qwen3-4b qwen3-8b qwen2.5-7b gemma-4-e4b openhathi-7b tamil-llama-7b sarvam-1; do
  ram_ok || { echo "[$(date -Is)] FAILED low RAM before $m" >> "$LOG"; exit 1; }
  echo "[$(date -Is)] start xfam $m" >> "$LOG"
  bash scripts/sweep.sh "configs/xfam_d044_$m.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED xfam $m" >> "$LOG"
done
for c in openhathi-7b_r1 openhathi-7b-swap_r1 openhathi-7b-swap_r2 openhathi-7b_r2; do
  ram_ok || { echo "[$(date -Is)] FAILED low RAM before $c" >> "$LOG"; exit 1; }
  echo "[$(date -Is)] start tokswap $c" >> "$LOG"
  bash scripts/sweep.sh "configs/tokswap_d044_$c.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED tokswap $c" >> "$LOG"
done
echo "[$(date -Is)] d044 done" >> "$LOG"
