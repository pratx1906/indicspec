#!/usr/bin/env bash
# D-045: second pass of the D-044 cross-family test, model order reversed. RAM-guarded (see D-044 incident).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d045.log
echo $$ > ~/.cache/indicspec/chain.pid
trap 'rm -f ~/.cache/indicspec/chain.pid' EXIT
bash scripts/mem_guard.sh &
ram_ok() { for i in $(seq 60); do a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 12 ] && return 0; echo "[$(date -Is)] waiting for RAM (${a} GB available)" >> "$LOG"; sleep 10; done; return 1; }
for m in sarvam-1 tamil-llama-7b openhathi-7b gemma-4-e4b qwen2.5-7b qwen3-8b qwen3-4b; do
  ram_ok || { echo "[$(date -Is)] FAILED low RAM before $m" >> "$LOG"; exit 1; }
  echo "[$(date -Is)] start xfam r2 $m" >> "$LOG"
  bash scripts/sweep.sh "configs/xfam_d044r2_$m.yaml" >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED xfam r2 $m" >> "$LOG"
done
echo "[$(date -Is)] d045 done" >> "$LOG"
