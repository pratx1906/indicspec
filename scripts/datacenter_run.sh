#!/usr/bin/env bash
# Re-run the paper's core experiments on another GPU (e.g. a data-centre A100/H100) and analyse them.
#
#   bash scripts/datacenter_run.sh <tag> [stage ...]
#
# <tag> names the hardware (e.g. h100, a100-80g). Every run is renamed "<tag>__<original run name>", so
# results never mix with the laptop runs in results/raw/ and each analysis is run with --prefix "<tag>__".
# Stages (default: all, in this order):
#   capacity  capacity curves, Qwen3-4B vs Gemma 4 E4B, plain + tuned copier, 6 languages, 1-96 users (D-041)
#   swap      same weights, two vocabularies: Qwen3-4B and OpenHathi-7B vs their 24k-word swaps (D-042, D-044)
#   xfam      capacity across 7 models / 4 families at fixed answer length (D-044)
#   poisson   random arrivals at 4 / 8 / 12 requests/s (D-043)
#   analyse   tables into results/tables/<tag>__*.json
# Needs: env/install_engines.sh done (venv-vllm, venv-cpu), `make data` done, Hugging Face access to the models
# in configs/models.yaml. Resumable: rerunning skips finished cells. See docs/DATACENTER.md.
set -uo pipefail
TAG="${1:?usage: datacenter_run.sh <tag> [stage ...]}"; shift
STAGES="${*:-capacity swap xfam poisson analyse}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
export PATH="$HOME/.local/bin:$PATH"
VPY="$HOME/.cache/indicspec/venv-vllm/bin/python"
CPY="$HOME/.cache/indicspec/venv-cpu/bin/python"
GEN="configs/generated/$TAG"
LOG="$HOME/.cache/indicspec/logs/datacenter_$TAG.log"
mkdir -p "$GEN" "$(dirname "$LOG")"
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# config with run_name prefixed by the tag (and an optional model substitution)
gen() {  # gen <source config> [<from model> <to model>]
  local src="configs/$1.yaml" dst="$GEN/$1.yaml"
  sed -e "s/^run_name: /run_name: ${TAG}__/" "$src" > "$dst"
  if [ $# -eq 3 ]; then sed -i "s/^model: $2\$/model: $3/" "$dst"; fi
  echo "$dst"
}
run() { log "start $1"; bash scripts/sweep.sh "$1" >> "$LOG" 2>&1 || log "FAILED $1"; }

nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv,noheader | tee -a "$LOG"
[ -d data/bench ] && ls data/bench/*.jsonl >/dev/null 2>&1 || { log "data/bench missing: run 'make data' first"; exit 1; }

log "downloading pinned models (skips those already cached)"
PYTHONPATH=src "$VPY" scripts/fetch_models.py >> "$LOG" 2>&1 || log "FAILED fetch_models (check Hugging Face access)"

for st in $STAGES; do case "$st" in
capacity)
  for m in qwen3-4b gemma-4-e4b; do run "$(gen capacity_d041_$m)"; done ;;
swap)
  log "building untrained swaps (CPU, needs ~2x model size in RAM)"
  "$VPY" scripts/build_swap.py --src Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
    --out "$HOME/.cache/indicspec/swap/qwen3-4b" >> "$LOG" 2>&1 || log "FAILED build qwen swap"
  "$VPY" scripts/build_swap.py --src sarvamai/OpenHathi-7B-Hi-v0.1-Base \
    --revision 2cb5807b852028defa07c56c96a7ff5c11f8df0e --out "$HOME/.cache/indicspec/d044/openhathi_swap" \
    >> "$LOG" 2>&1 || log "FAILED build openhathi swap"
  for c in qwen3-4b_r1 qwen3-4b-swap_r1 qwen3-4b-swap_r2 qwen3-4b_r2; do
    if [[ $c == *swap* ]]; then run "$(gen tokswap_d042_$c qwen3-4b-swap qwen3-4b-swap0)"; else run "$(gen tokswap_d042_$c)"; fi
  done
  for c in openhathi-7b_r1 openhathi-7b-swap_r1 openhathi-7b-swap_r2 openhathi-7b_r2; do run "$(gen tokswap_d044_$c)"; done ;;
xfam)
  for m in qwen3-4b qwen3-8b qwen2.5-7b gemma-4-e4b openhathi-7b tamil-llama-7b sarvam-1; do run "$(gen xfam_d044_$m)"; done ;;
poisson)
  for m in gemma-4-e4b qwen3-4b; do for r in 4 8 12; do run "$(gen poisson_d043_${m}_r$r)"; done; done ;;
analyse)
  P="${TAG}__"
  PYTHONPATH=src "$CPY" -m indicspec.analysis.capacity_curves "${P}capacity_d041_*" --out "results/tables/${P}capacity.json" >> "$LOG" 2>&1
  PYTHONPATH=src "$CPY" scripts/d042_tokswap.py --prefix "$P" --out "results/tables/${P}tokswap_qwen.json" >> "$LOG" 2>&1
  PYTHONPATH=src "$CPY" scripts/d044_analysis.py --prefix "$P" --out "results/tables/${P}xfam_and_openhathi_swap.json" >> "$LOG" 2>&1
  PYTHONPATH=src "$CPY" scripts/poisson_summary.py "${P}poisson_d043_*" --out "results/tables/${P}poisson.json" >> "$LOG" 2>&1
  log "analysis written to results/tables/${P}*.json; add CLAIMS rows and update README (docs/DATACENTER.md)" ;;
*) log "unknown stage $st" ;;
esac; done
log "datacenter_run $TAG done"
