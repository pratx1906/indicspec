#!/usr/bin/env bash
# D-036 stage 0 chain (one GPU job at a time): Qwen3-4B answers -> copier/oracle -> decode costs -> text drafters.
# Each step is skipped when its output exists (results are append-only). Log: ~/.cache/indicspec/logs/d036.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" VLLM_WSL2_ENABLE_PIN_MEMORY=1 HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
OUT="$REPO/results/raw/replay_d036"
PY=~/.cache/indicspec/venv-vllm/bin/python
LOG=~/.cache/indicspec/logs/d036.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
step() { # step <output-file> <args...>
  local f=$1; shift
  if [ -e "$OUT/$f" ]; then log "skip $f"; return 0; fi
  log "start $*"
  (cd "$REPO" && PYTHONPATH=src "$PY" scripts/replay_textdraft.py "$@" >> "$LOG" 2>&1) \
    && log "done $f" || log "FAILED $* (continuing)"
}
log "d036 chain start"
step answers.jsonl target
step copier_oracle.jsonl copier
step cost_qwen3-4b.json cost qwen3-4b
for d in qwen3-0.6b sarvam-1 gemma-4-e4b lumma-0.6b; do
  step "draft_$d.jsonl" draft "$d"
  step "cost_$d.json" cost "$d"
done
log "d036 chain exit"
