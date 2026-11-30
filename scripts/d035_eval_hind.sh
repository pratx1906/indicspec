#!/usr/bin/env bash
# D-035: after H-ind training stops (marker $W/hind/.trained), point $W/hind/head at its newest checkpoint
# and run the first H-ind check on the tuning split (configs/tune_d035_hind_vllm_4b.yaml).
set -uo pipefail
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035
LOG=~/.cache/indicspec/logs/d035_chain.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
until [ -f "$W/hind/.trained" ]; do sleep 30; done
CK=$(find "$W/hind/ckpt" -mindepth 1 -maxdepth 2 -name config.json -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2)
[ -n "$CK" ] || { log "eval: no checkpoint with config.json under $W/hind/ckpt"; exit 1; }
ln -sfn "$CK" "$W/hind/head"
log "eval: H-ind head -> $CK; starting tune_d035_hind_vllm_4b"
cd "$REPO" && bash scripts/sweep.sh configs/tune_d035_hind_vllm_4b.yaml >> "$LOG" 2>&1
log "eval: sweep exit $?"
