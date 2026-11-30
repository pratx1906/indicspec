#!/usr/bin/env bash
# D-035 Amendment 3: train the English-only control head (H-en) on the same number of training tokens as
# H-ind, one epoch, then run the pre-set evaluation (configs/final_d035_vllm_4b.yaml) on report items.
# A file ~/.cache/indicspec/d035/STOP stops the chain between stages.
set -uo pipefail
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035
LOG=~/.cache/indicspec/logs/d035_chain.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
stop_requested() { [ -f "$W/STOP" ] && { log "STOP file found; final chain stops"; exit 0; }; }
log "final chain start"
stop_requested
if [ ! -f "$W/hen/.matched" ]; then
  [ -f "$W/hen/rows_full.jsonl" ] || mv "$W/hen/rows.jsonl" "$W/hen/rows_full.jsonl"
  ~/.cache/indicspec/venv-cpu/bin/python - "$W" >> "$LOG" 2>&1 <<'PY' || { log "matching failed"; exit 1; }
import json, sys, pathlib
w = pathlib.Path(sys.argv[1])
target = sum(len(json.loads(l)["input_ids"]) for l in open(w / "hind/rows.jsonl"))
n = tok = 0
with open(w / "hen/rows_full.jsonl") as f, open(w / "hen/rows.jsonl", "w") as out:
    for line in f:
        if tok >= target:
            break
        tok += len(json.loads(line)["input_ids"]); n += 1; out.write(line)
print(f"H-en matched to H-ind: {n} conversations, {tok} tokens (H-ind {target})")
PY
  touch "$W/hen/.matched"
fi
stop_requested
bash "$REPO/scripts/d035_train.sh" hen 1 || { log "train hen failed"; exit 1; }
CK=$(find "$W/hen/ckpt" -mindepth 1 -maxdepth 2 -name config.json -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2)
[ -n "$CK" ] || { log "no H-en checkpoint"; exit 1; }
ln -sfn "$CK" "$W/hen/head"
log "H-en head -> $CK"
stop_requested
cd "$REPO" && bash scripts/sweep.sh configs/final_d035_vllm_4b.yaml >> "$LOG" 2>&1
log "final sweep exit $?"
