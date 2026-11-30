#!/usr/bin/env bash
# D-037 probe chain: coverage -> held-out loss (original, swapped) -> +30 min training on unseen rows -> loss again.
set -uo pipefail
export HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
PY=~/.cache/indicspec/venv-train/bin/python
LOG=~/.cache/indicspec/logs/d037_probe.log
W=~/.cache/indicspec/d037
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
cd "$REPO"
log "probe start"
"$PY" scripts/d037_probe.py coverage >> "$LOG" 2>&1 || log "coverage FAILED"
"$PY" scripts/d037_probe.py loss original original >> "$LOG" 2>&1 || log "loss original FAILED"
"$PY" scripts/d037_probe.py loss "$W/model" swapped150 >> "$LOG" 2>&1 || log "loss swapped FAILED"
if [ ! -f "$W/model_plus30/config.json" ]; then
  D037_BASE="$W/model" D037_START=15640 D037_MAX_MIN=30 D037_OUT=model_plus30 \
    "$PY" scripts/d037_swap.py train >> "$LOG" 2>&1 || log "train +30 FAILED"
fi
"$PY" scripts/d037_probe.py loss "$W/model_plus30" swapped180 >> "$LOG" 2>&1 || log "loss +30 FAILED"
log "probe done"
# same-answer-set rerun (probe fixed to filter by the original tokenizer's length for every model)
"$PY" scripts/d037_probe.py loss original original_v2 >> "$LOG" 2>&1 || log "loss original v2 FAILED"
"$PY" scripts/d037_probe.py loss "$W/model" swapped150_v2 >> "$LOG" 2>&1 || log "loss swapped v2 FAILED"
log "probe v2 done"
