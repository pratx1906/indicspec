#!/usr/bin/env bash
# D-029 follow-up (a), remainder: Qwen3-4B fp32 A5 + A0b with max_model_len 2048 (DFlash in fp32 lacks KV
# memory at 4096; the longest test prompt is 993 tokens, so the cap changes capacity only, not numerics).
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1
L=$HOME/.cache/indicspec/logs/sampling_test2.log
until grep -q "8b nocache exit" "$L" 2>/dev/null; do sleep 30; done
echo "=== $(date '+%F %T') 4b fp32 remainder start" >> "$L"
uv run --no-sync python -m indicspec.harness.sampling_test --model qwen3-4b --arms A1:8 A5:15 --dtype float32 --tag fp32 --max-model-len 2048 >> "$L" 2>&1
echo "=== $(date '+%F %T') 4b fp32 remainder exit $?" >> "$L"
