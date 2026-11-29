#!/usr/bin/env bash
# D-032: Gemma 4 E4B steps re-run after the replication chain (first attempt failed on a snapshot missing
# README.md; fixed in hub.local_snapshot). Resumable sweeps skip finished cells.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
until grep -q "replicate exit" "$HOME/.cache/indicspec/logs/f1_replicate.log" 2>/dev/null; do sleep 30; done
L=$HOME/.cache/indicspec/logs/f1_gemma.log
{
  echo "=== $(date '+%F %T') gemma tuning"
  bash scripts/sweep.sh configs/tune_vllm_gemma4.yaml
  echo "=== $(date '+%F %T') gemma calibrate"
  UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1 uv run python -m indicspec.drafters.calibrate \
    --run tune_vllm_gemma4 --model gemma-4-e4b --arm-prefix A1-k8
  echo "=== $(date '+%F %T') gemma replication"
  bash scripts/sweep.sh configs/explore_f1_vllm_gemma4.yaml
  echo "=== $(date '+%F %T') gemma exit"
} > "$L" 2>&1
