#!/usr/bin/env bash
# D-031 P1 engine run, queued after the D-029 sampling test (one GPU job at a time).
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/sampling_test2.log
until grep -q "4b fp32 remainder exit" "$L" 2>/dev/null; do sleep 30; done
sleep 20
bash scripts/sweep.sh configs/explore_p1_lookup_vllm_4b.yaml > "$HOME/.cache/indicspec/logs/p1_lookup.log" 2>&1
echo "=== $(date '+%F %T') p1 sweep exit $?" >> "$HOME/.cache/indicspec/logs/p1_lookup.log"
