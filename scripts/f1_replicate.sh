#!/usr/bin/env bash
# D-032 replication chain (one GPU job at a time): Gemma tuning outputs -> Gemma F1 table (CPU) ->
# Qwen3-8B replication -> Gemma 4 E4B replication.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/f1_replicate.log
{
  echo "=== $(date '+%F %T') gemma tuning start"
  bash scripts/sweep.sh configs/tune_vllm_gemma4.yaml
  echo "=== $(date '+%F %T') gemma calibrate"
  UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1 uv run python -m indicspec.drafters.calibrate \
    --run tune_vllm_gemma4 --model gemma-4-e4b --arm-prefix A1-k8
  echo "=== $(date '+%F %T') 8b replication start"
  bash scripts/sweep.sh configs/explore_f1_vllm_8b.yaml
  echo "=== $(date '+%F %T') gemma replication start"
  bash scripts/sweep.sh configs/explore_f1_vllm_gemma4.yaml
  echo "=== $(date '+%F %T') replicate exit"
} > "$L" 2>&1
