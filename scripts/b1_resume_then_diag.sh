#!/usr/bin/env bash
# Resume the interrupted Qwen3-8B B1 sweep (resumable: finished cells are kept), then the D-034 diagnostic run.
export PATH="$HOME/.local/bin:$PATH"
cd "/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
mkdir -p results/raw/diag_b1_vllm_qwen3-4b
L=$HOME/.cache/indicspec/logs/b1_resume_diag.log
{
  echo "=== $(date '+%F %T') resume 8b"; bash scripts/sweep.sh configs/explore_b1_vllm_qwen3-8b.yaml
  echo "=== $(date '+%F %T') diagnostic"; bash scripts/sweep.sh configs/diag_b1_vllm_qwen3-4b.yaml
  echo "=== $(date '+%F %T') resume-diag done"
} > "$L" 2>&1
