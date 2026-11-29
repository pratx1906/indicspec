#!/usr/bin/env bash
# D-034 B2 evaluation on Qwen3-4B (ABBA, cool-down). One GPU job.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/b2_4b.log
bash scripts/sweep.sh configs/explore_b2_vllm_qwen3-4b.yaml > "$L" 2>&1
echo "=== $(date '+%F %T') b2 4b exit $?" >> "$L"
