#!/usr/bin/env bash
# D-035 (Amendment 1): train one EAGLE-3 head for Qwen3-4B with vLLM Speculators in online mode:
# a vLLM server on the same GPU extracts FP8 hidden states on demand; nothing is kept on disk.
# Input: $W/<name>/rows.jsonl from indicspec.drafters.train_audit.
# Usage: d035_train.sh <hind|hen> [epochs] [max_steps]. Resumable (Speculators checkpoints + markers).
# Log: ~/.cache/indicspec/logs/d035_train_<name>.log
set -euo pipefail
NAME=$1; EPOCHS=${2:-2}; MAX_STEPS=${3:-}
export PATH="$HOME/.local/bin:$PATH" VLLM_WSL2_ENABLE_PIN_MEMORY=1 HF_HUB_OFFLINE=1
W=~/.cache/indicspec/d035; D=$W/$NAME
LOG=~/.cache/indicspec/logs/d035_train_$NAME.log
SPEC=~/.cache/indicspec/venv-train/bin/speculators
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c)
PORT=8101
VLLM_UTIL=${VLLM_UTIL:-0.42}
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
log "start $NAME epochs=$EPOCHS max_steps=${MAX_STEPS:-none} vllm_util=$VLLM_UTIL"
[ -s "$D/rows.jsonl" ] || { log "missing $D/rows.jsonl (run train_audit first)"; exit 1; }

if [ ! -f "$D/.prep" ]; then
  "$SPEC" prepare-data --model "$SNAP" --data "$D/rows.jsonl" --output "$D/prep" --seq-length 2048 \
    --token-freq-path "$D/token_freq.pt" --no-skip-token-freq --overwrite >> "$LOG" 2>&1
  touch "$D/.prep"; log "prepared"
fi

if [ ! -f "$D/.trained" ]; then
  mkdir -p "$D/hs"
  ~/.cache/indicspec/venv-vllm/bin/python -m vllm.entrypoints.cli.main serve "$SNAP" --host 127.0.0.1 \
    --port $PORT --dtype bfloat16 --max-model-len 2560 --gpu-memory-utilization "$VLLM_UTIL" \
    --max-num-seqs 16 --seed 0 \
    --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [2, 18, 33, 36]}}}' \
    --kv_transfer_config "{\"kv_connector\": \"FP8HiddenStatesConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_module_path\": \"hs_connectors.fp8_hidden_states_connector\", \"kv_connector_extra_config\": {\"shared_storage_path\": \"$D/hs\"}}" \
    >> "$D/vllm_hs.log" 2>&1 &
  SP=$!
  trap 'kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true' EXIT
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
  curl -sf http://127.0.0.1:$PORT/health >/dev/null || { log "extract server failed"; exit 1; }
  log "extract server up"
  EXTRA=()
  [ -n "$MAX_STEPS" ] && EXTRA+=(--max-steps "$MAX_STEPS")
  "$SPEC" train --speculator-type eagle3 --verifier-name-or-path "$SNAP" --seed 0 \
    --data-path "$D/prep" --hidden-states-path "$D/hs" --hidden-states-backend fp8 \
    --vllm-endpoint "http://127.0.0.1:$PORT/v1" --on-missing generate \
    --token-freq-path "$D/token_freq.pt" --draft-vocab-size 32000 --total-seq-len 2048 \
    --hidden-states-dtype bfloat16 --epochs "$EPOCHS" --checkpoint-freq 0.25 --save-best \
    --save-path "$D/ckpt" --run-name "d035-$NAME" --log-dir "$D/tb" "${EXTRA[@]}" >> "$LOG" 2>&1
  kill $SP; wait $SP 2>/dev/null || true; trap - EXIT
  [ -z "$MAX_STEPS" ] && touch "$D/.trained"
  log "trained"
fi
log "done $NAME"
