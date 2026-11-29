#!/usr/bin/env bash
# D-034 B1 runs, one GPU job at a time: Qwen3-4B, Qwen3-8B, Gemma 4 E4B, then Qwen2.5-7B once downloaded.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
L=$HOME/.cache/indicspec/logs/b1.log
{
  for M in qwen3-4b qwen3-8b gemma-4-e4b; do
    echo "=== $(date '+%F %T') $M"; bash scripts/sweep.sh configs/explore_b1_vllm_$M.yaml
  done
  until grep -q "=== exit" "$HOME/.cache/indicspec/logs/dl_qwen25.log" 2>/dev/null; do sleep 30; done
  S=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/* | head -1)
  HF_HUB_OFFLINE=1 PYTHONPATH=src ~/.cache/indicspec/venv-cpu/bin/python -m indicspec.drafters.bytecomp_table --path "$S" --name qwen2.5-7b
  echo "=== $(date '+%F %T') qwen2.5-7b"; bash scripts/sweep.sh configs/explore_b1_vllm_qwen2.5-7b.yaml
  echo "=== $(date '+%F %T') b1 exit"
} > "$L" 2>&1
