#!/usr/bin/env bash
# D-029 follow-up: sampling-distribution test with bf16 batch noise removed (4B fp32) or averaged (8B no prefix cache).
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1
L=$HOME/.cache/indicspec/logs/sampling_test2.log
echo "=== $(date '+%F %T') start" >> "$L"
uv run --no-sync python -m indicspec.harness.sampling_test --model qwen3-4b --arms A1:8 A5:15 --dtype float32 --tag fp32 >> "$L" 2>&1
echo "=== $(date '+%F %T') 4b fp32 exit $?" >> "$L"
uv run --no-sync python -m indicspec.harness.sampling_test --model qwen3-8b --arms A3:3 A4:3 A5:15 --no-prefix-cache --tag nocache >> "$L" 2>&1
echo "=== $(date '+%F %T') 8b nocache exit $?" >> "$L"
