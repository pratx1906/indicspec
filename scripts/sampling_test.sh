#!/usr/bin/env bash
# Sampling-distribution correctness test (D-029): every reported arm on both models, then analysis.
# Usage: bash scripts/sampling_test.sh            (resumable: arms already collected are skipped)
#        bash scripts/sampling_test.sh selftest   (CPU unit tests incl. scipy, no GPU)
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1
if [ "$1" = "selftest" ]; then
  uv run --no-sync python -m pytest -q tests/test_sampling_test.py; exit $?
fi
L=$HOME/.cache/indicspec/logs/sampling_test.log
echo "=== $(date '+%F %T') start" >> "$L"
uv run --no-sync python -m indicspec.harness.sampling_test --model qwen3-4b --arms A1:8 A5:15 >> "$L" 2>&1
echo "=== $(date '+%F %T') 4b exit $?" >> "$L"
uv run --no-sync python -m indicspec.harness.sampling_test --model qwen3-8b --arms A3:3 A4:3 A5:15 >> "$L" 2>&1
echo "=== $(date '+%F %T') 8b exit $?" >> "$L"
touch "$HOME/.cache/indicspec/logs/sampling_test.done"
