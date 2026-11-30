#!/usr/bin/env bash
# D-036 stage 1: train the small then the medium text drafter (one GPU job at a time).
set -uo pipefail
export HF_HUB_OFFLINE=1
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
PY=~/.cache/indicspec/venv-train/bin/python
mkdir -p ~/.cache/indicspec/logs ~/.cache/indicspec/d036
for s in small medium; do
  L=~/.cache/indicspec/logs/d036_train_$s.log
  if [ -f ~/.cache/indicspec/d036/tiny-$s/config.json ]; then echo "skip $s" >> "$L"; continue; fi
  (cd "$REPO" && "$PY" scripts/d036_tiny_train.py "$s" 3 >> "$L" 2>&1) || echo "FAILED $s" >> "$L"
done
