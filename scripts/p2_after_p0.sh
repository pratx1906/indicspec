#!/usr/bin/env bash
# D-031 P2 stage 0, after P0 (one GPU job at a time).
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/p0_sampler.log
until grep -q "p0 exit" "$L" 2>/dev/null; do sleep 30; done
sleep 10
HF_HUB_OFFLINE=1 PYTHONPATH=src "$HOME/.cache/indicspec/venv-vllm/bin/python" scripts/p2_stage0.py --n 20 \
  > "$HOME/.cache/indicspec/logs/p2_stage0.log" 2>&1
echo "=== $(date '+%F %T') p2 stage0 exit $?" >> "$HOME/.cache/indicspec/logs/p2_stage0.log"
