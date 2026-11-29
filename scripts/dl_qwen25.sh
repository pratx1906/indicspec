#!/usr/bin/env bash
# D-034 generality model: Qwen2.5-7B-Instruct weights at the revision pinned in configs/models.yaml.
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
PYTHONPATH=src ~/.cache/indicspec/venv-cpu/bin/python -c "
from indicspec.hub import download_snapshot
print(download_snapshot('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28'))
" > ~/.cache/indicspec/logs/dl_qwen25.log 2>&1
echo "=== exit $?" >> ~/.cache/indicspec/logs/dl_qwen25.log
