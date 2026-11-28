#!/usr/bin/env bash
# D-031 P0: numerics-free rejection-sampler check, after the P1 engine run (one GPU job at a time).
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/p1_lookup.log
until grep -q "p1 sweep exit" "$L" 2>/dev/null; do sleep 30; done
sleep 10
PYTHONPATH=src "$HOME/.cache/indicspec/venv-vllm/bin/python" -m indicspec.harness.sampler_check \
  > "$HOME/.cache/indicspec/logs/p0_sampler.log" 2>&1
echo "=== $(date '+%F %T') p0 exit $?" >> "$HOME/.cache/indicspec/logs/p0_sampler.log"
