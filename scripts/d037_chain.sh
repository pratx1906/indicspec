#!/usr/bin/env bash
# D-037 kill test chain (one GPU job at a time): train the swapped model, then evaluate it against the original.
set -uo pipefail
export HF_HUB_OFFLINE=1 VLLM_WSL2_ENABLE_PIN_MEMORY=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
LOG=~/.cache/indicspec/logs/d037.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
cd "$REPO"
log "train start"
if [ ! -f ~/.cache/indicspec/d037/model/config.json ]; then
  ~/.cache/indicspec/venv-train/bin/python scripts/d037_swap.py train >> "$LOG" 2>&1 || { log "train FAILED"; exit 1; }
fi
log "eval start"
PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/d037_swap.py eval >> "$LOG" 2>&1 || { log "eval FAILED"; exit 1; }
log "chain done"
