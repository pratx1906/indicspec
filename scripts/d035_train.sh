#!/usr/bin/env bash
# D-035 step 4/5: train one EAGLE-3 head for Qwen3-4B with vLLM Speculators (offline, FP8 hidden states).
# Usage: d035_train.sh <hind|hen> [epochs]. Resumable per stage (markers in $W/<name>/).
# Log: ~/.cache/indicspec/logs/d035_train_<name>.log
set -euo pipefail
NAME=$1; EPOCHS=${2:-5}
export PATH="$HOME/.local/bin:$PATH" VLLM_WSL2_ENABLE_PIN_MEMORY=1 HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035; D=$W/$NAME; mkdir -p "$D"
LOG=~/.cache/indicspec/logs/d035_train_$NAME.log
SPEC=~/.cache/indicspec/venv-train/bin/speculators
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c)
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
log "start $NAME epochs=$EPOCHS"

if [ ! -f "$D/.rows" ]; then
  ~/.cache/indicspec/venv-cpu/bin/python - "$REPO/data/train/d035/$NAME.jsonl" "$W/answers.jsonl" "$D/rows.jsonl" <<'PY'
import json, sys
ids = {json.loads(l)["id"] for l in open(sys.argv[1], encoding="utf-8")}
n = 0
with open(sys.argv[3], "w", encoding="utf-8") as out:
    for line in open(sys.argv[2], encoding="utf-8"):
        r = json.loads(line)
        if r.get("primary_id", r.get("id")) in ids or r.get("id") in ids:
            out.write(json.dumps({"input_ids": r["input_ids"], "loss_mask": r["loss_mask"]}) + "\n"); n += 1
print("rows", n, "of", len(ids))
PY
  touch "$D/.rows"; log "rows written $(wc -l < "$D/rows.jsonl")"
fi

if [ ! -f "$D/.prep" ]; then
  "$SPEC" prepare-data --model "$SNAP" --data "$D/rows.jsonl" --output "$D/prep" --seq-length 2048 \
    --token-freq-path "$D/token_freq.pt" --no-skip-token-freq --overwrite >> "$LOG" 2>&1
  touch "$D/.prep"; log "prepared"
fi

if [ ! -f "$D/.hs" ]; then
  ~/.cache/indicspec/venv-vllm/bin/python -m vllm.entrypoints.cli.main serve "$SNAP" --host 127.0.0.1 --port 8101 \
    --dtype bfloat16 --max-model-len 2560 --gpu-memory-utilization 0.85 --max-num-seqs 64 --seed 0 \
    --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [2, 18, 33, 36]}}}' \
    --kv_transfer_config "{\"kv_connector\": \"FP8HiddenStatesConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_module_path\": \"hs_connectors.fp8_hidden_states_connector\", \"kv_connector_extra_config\": {\"shared_storage_path\": \"$D/hs_tmp\"}}" \
    >> "$D/vllm_hs.log" 2>&1 &
  SP=$!
  trap 'kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true' EXIT
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:8101/health >/dev/null && break; sleep 5; done
  "$SPEC" generate-offline-data --model "$SNAP" --preprocessed-data "$D/prep" --endpoint http://127.0.0.1:8101/v1 \
    --output "$D/hs" --concurrency 32 >> "$LOG" 2>&1
  kill $SP; wait $SP 2>/dev/null || true; trap - EXIT
  touch "$D/.hs"; log "hidden states $(du -sh "$D/hs" | cut -f1)"
fi

if [ ! -f "$D/.trained" ]; then
  "$SPEC" train --speculator-type eagle3 --verifier-name-or-path "$SNAP" --seed 0 \
    --data-path "$D/prep" --hidden-states-path "$D/hs" --hidden-states-backend fp8 --on-missing raise \
    --token-freq-path "$D/token_freq.pt" --draft-vocab-size 32000 --total-seq-len 2048 \
    --hidden-states-dtype bfloat16 --epochs "$EPOCHS" --save-best --save-path "$D/ckpt" \
    --run-name "d035-$NAME" --log-dir "$D/tb" >> "$LOG" 2>&1
  touch "$D/.trained"; log "trained"
fi
log "done $NAME"
