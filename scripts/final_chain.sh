#!/usr/bin/env bash
# D-034 SGLang corpus test, then the D-033 fastserve validation on two new models (one GPU job at a time).
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/final_chain.log
H=$HOME/.cache/huggingface/hub
{
  echo "=== $(date '+%F %T') sglang"
  bash scripts/sweep.sh configs/explore_b1_sglang_qwen3-4b.yaml
  echo "=== $(date '+%F %T') fastserve validation"
  for m in models--Qwen--Qwen2.5-7B-Instruct models--Telugu-LLM-Labs--Indic-gemma-7b-finetuned-sft-Navarasa-2.0; do
    snap=$(ls -d $H/$m/snapshots/* | head -1)
    name=$(echo $m | sed 's/models--//; s/--/_/g')
    echo "=== $(date '+%F %T') fastserve $name"
    UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1 \
      uv run python -m indicspec.fastserve tune --model "$snap" --name "$name" --n 8 --concurrency 1,8,32
  done
  echo "=== $(date '+%F %T') final chain done"
} > "$L" 2>&1
