#!/usr/bin/env bash
# D-033 validation of fastserve on models not used in the study (one GPU job at a time); runs after the
# D-034 SGLang job. First attempt (2026-11-29 17:21) stopped before any GPU work: Navarasa has no chat
# template, now handled by sweep.encode_messages.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
until grep -q "sglang exit" "$HOME/.cache/indicspec/logs/b1_sglang.log" 2>/dev/null; do sleep 30; done
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1
L=$HOME/.cache/indicspec/logs/fastserve_validate.log
H=$HOME/.cache/huggingface/hub
{
  for m in models--Qwen--Qwen2.5-7B-Instruct models--Telugu-LLM-Labs--Indic-gemma-7b-finetuned-sft-Navarasa-2.0; do
    snap=$(ls -d $H/$m/snapshots/* | head -1)
    name=$(echo $m | sed 's/models--//; s/--/_/g')
    echo "=== $(date '+%F %T') $name"
    uv run python -m indicspec.fastserve tune --model "$snap" --name "$name" --n 8 --concurrency 1,8,32
  done
  echo "=== $(date '+%F %T') validate exit"
} > "$L" 2>&1
