#!/usr/bin/env bash
# D-044: after the chain, a clean Qwen3-4B rerun (three earlier cells ran just before the crash). RAM-guarded.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d044.log
until grep -q "d044 done" "$LOG" 2>/dev/null; do sleep 60; done
echo $$ > ~/.cache/indicspec/chain.pid
trap 'rm -f ~/.cache/indicspec/chain.pid' EXIT
bash scripts/mem_guard.sh &
echo "[$(date -Is)] start xfam qwen3-4b clean rerun" >> "$LOG"
bash scripts/sweep.sh configs/xfam_d044c_qwen3-4b.yaml >> "$LOG" 2>&1 || echo "[$(date -Is)] FAILED xfam qwen3-4b rerun" >> "$LOG"
echo "[$(date -Is)] d044 rerun done" >> "$LOG"
