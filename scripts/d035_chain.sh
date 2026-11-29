#!/usr/bin/env bash
# D-035 (Amendment 1) chain, one GPU job at a time: answers for the audited prompt pools ->
# answer audit (final training rows + audit.json) -> train H-ind -> train H-en (matched control).
# A file ~/.cache/indicspec/d035/STOP makes the chain stop before its next stage.
set -uo pipefail
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035
LOG=~/.cache/indicspec/logs/d035_chain.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
stop_requested() { [ -f "$W/STOP" ] && { log "STOP file found; chain stops"; exit 0; }; }
log "chain v2 start"
stop_requested
bash "$REPO/scripts/d035_gen.sh" || { log "gen failed"; exit 1; }
grep -q "d035_gen exit 0" ~/.cache/indicspec/logs/d035_gen.log || { log "gen did not exit 0"; exit 1; }
stop_requested
cd "$REPO" && PYTHONPATH=src HF_HUB_OFFLINE=1 ~/.cache/indicspec/venv-cpu/bin/python \
  -m indicspec.drafters.train_audit --answers "$W/answers.jsonl" --work "$W" >> "$LOG" 2>&1 \
  || { log "audit failed"; exit 1; }
log "audit done"
for name in hind hen; do
  stop_requested
  bash "$REPO/scripts/d035_train.sh" "$name" "${EPOCHS:-2}" || { log "train $name failed"; exit 1; }
  log "train $name ok"
done
log "chain exit 0"
