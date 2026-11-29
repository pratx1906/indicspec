#!/usr/bin/env bash
# D-035 (Amendment 1): Qwen3-4B answers (greedy, thinking off, <=1024 tokens) to the audited prompt pools.
# Resumable (--resume). Log: ~/.cache/indicspec/logs/d035_gen.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" VLLM_WSL2_ENABLE_PIN_MEMORY=1 HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035; mkdir -p "$W"
LOG=~/.cache/indicspec/logs/d035_gen.log
echo "d035_gen start $(date -Is)" >> "$LOG"
~/.cache/indicspec/venv-cpu/bin/python - "$REPO/data/train/d035" "$W/all_v2.jsonl" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); seen = {}
for name in ("hind_pool", "hen_pool"):
    for line in (d / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line); seen.setdefault(r["id"], r)
pathlib.Path(sys.argv[2]).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in seen.values()), encoding="utf-8")
print("unique prompts", len(seen))
PY
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c)
~/.cache/indicspec/venv-vllm/bin/vllm serve "$SNAP" --host 127.0.0.1 --port 8100 \
  --dtype bfloat16 --max-model-len 6144 --gpu-memory-utilization 0.88 --max-num-seqs 128 --seed 0 \
  >> "$W/vllm_gen.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true' EXIT
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8100/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:8100/health >/dev/null || { echo "server failed" >> "$LOG"; exit 1; }
cd "$W"
~/.cache/indicspec/venv-train/bin/speculators regenerate-responses \
  --endpoint http://127.0.0.1:8100/v1/chat/completions --model "$SNAP" \
  --dataset "$W/all_v2.jsonl" --max-tokens 1024 --concurrency 128 \
  --sampling-params '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}' \
  --outfile "$W/answers.jsonl" --resume >> "$LOG" 2>&1
echo "d035_gen exit $? $(date -Is) rows $(wc -l < "$W/answers.jsonl")" >> "$LOG"
