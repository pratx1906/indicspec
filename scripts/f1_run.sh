#!/usr/bin/env bash
# D-032 F1 evaluation run on Qwen3-4B (vLLM). One GPU job.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/f1_vllm_4b.log
bash scripts/sweep.sh configs/explore_f1_vllm_4b.yaml > "$L" 2>&1
echo "=== $(date '+%F %T') f1 4b exit $?" >> "$L"
