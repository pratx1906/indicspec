#!/usr/bin/env bash
# D-034 SGLang run, after the vLLM B1 chain (one GPU job at a time).
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
until grep -q "b1 exit" "$HOME/.cache/indicspec/logs/b1.log" 2>/dev/null; do sleep 30; done
L=$HOME/.cache/indicspec/logs/b1_sglang.log
bash scripts/sweep.sh configs/explore_b1_sglang_qwen3-4b.yaml > "$L" 2>&1
echo "=== $(date '+%F %T') sglang exit $?" >> "$L"
