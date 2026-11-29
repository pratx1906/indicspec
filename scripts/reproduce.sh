#!/usr/bin/env bash
# Rebuild every results table that comes from raw logs, then check it matches the committed copy.
# Usage (WSL): bash scripts/reproduce.sh            # CPU only; needs the Qwen3 tokenizer in HF cache
# Prints one line per table: "same" or "CHANGED" (with a diff stat). Exit code 1 if anything changed.
# Not covered (need the benchmark data or drafter checkpoints, not just raw logs): token_tax,
# fragmentation_ref, coverage_ref, vocab_classes, oracle_tau_bound, graft_*. Figures are separate
# (scripts/figures.sh).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."   # works from any clone
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/indicspec/venv-cpu HF_HUB_OFFLINE=1
uv sync -q --extra analysis --extra data
# The prompt files are not in git (licences, D-013): rebuild them from the pinned sources if missing.
if ! ls data/bench/*.jsonl > /dev/null 2>&1; then
  echo "+ python -m indicspec.data.build --verify (data/bench missing)"
  HF_HUB_OFFLINE=0 uv run python -m indicspec.data.build --verify > /dev/null || { echo "FAILED: data build"; exit 2; }
fi
py() { echo "+ python -m $*"; uv run python -m "$@" > /dev/null || { echo "FAILED: $*"; exit 2; }; }
# Telemetry timestamps are local wall time on the measuring machine (IST, UTC+5:30). Pass the offset so
# the VRAM exclusions (and so the 8B numbers) do not depend on the analysing machine's time zone (D-030).
TZOFF=(--telemetry-utc-offset 5.5)

for r in pilot_vllm_4b pilot_vllm_8b; do [ -d "results/raw/$r" ] && py indicspec.analysis.pilot --run "$r"; done
for r in tune_vllm_4b tune_vllm_8b; do py indicspec.analysis.tuning --run "$r"; done
for r in confirm_vllm_4b confirm_vllm_8b; do
  # a run is only analysed once complete (288/288 cells for 8B, 324 for 4B); partial runs are skipped
  n=$(cat results/raw/$r/*/cells.jsonl 2>/dev/null | wc -l)
  want=$( [ "$r" = confirm_vllm_4b ] && echo 324 || echo 288 )
  if [ "$n" -ge "$want" ]; then
    py indicspec.analysis.confirm --run "$r" "${TZOFF[@]}"
    py indicspec.analysis.breakdown --run "$r"
  else
    echo "skip $r ($n/$want cells)"
  fi
done
# the combined analysis holds every final verdict and every 8B number in the README and report
py indicspec.analysis.confirm --run confirm_vllm_4b --run confirm_vllm_8b   --name "confirm_vllm_4b+confirm_vllm_8b" "${TZOFF[@]}"
py indicspec.analysis.xengine
# exploratory (D-026, D-028)
for r in explore_sampled_vllm_4b explore_long_vllm_4b; do py indicspec.analysis.pilot --run "$r"; done
py indicspec.analysis.thinking --runs explore_sampled_vllm_4b --out explore_sampled_vs_greedy_vllm_4b --no-decode
py indicspec.analysis.thinking --runs explore_thinking_s1_vllm_4b explore_thinking_s2_vllm_4b
py indicspec.analysis.convergence
echo "+ python scripts/crossmodel_topup.py"; uv run python scripts/crossmodel_topup.py > /dev/null || { echo "FAILED: crossmodel_topup"; exit 2; }

# step 3 and fixes (exploratory: D-029, D-031, D-032, D-034)
py indicspec.analysis.replay_lookup --run confirm_vllm_4b
py indicspec.analysis.p1_engine --run explore_p1_lookup_vllm_4b
py indicspec.analysis.p1_engine --run explore_f1_vllm_4b --pair A8.triton:A8.pooled-triton --pair A8.triton:A1.k8-triton
for r in explore_f1_vllm_8b explore_f1_vllm_gemma4; do py indicspec.analysis.p1_engine --run "$r"; done
for r in explore_b1_vllm_qwen3-4b explore_b1_vllm_qwen3-8b; do
  py indicspec.analysis.p1_engine --run "$r" --pair A9.triton:A7.triton
done
py indicspec.analysis.p1_engine --run explore_b2_vllm_qwen3-4b --merge A7.abba1=A7 --merge A7.abba2=A7   --merge A10.abba1=A10 --merge A10.abba2=A10 --pair A10:A7
py indicspec.analysis.p1_engine --run explore_b1_sglang_qwen3-4b --base A1 --pair A1.corpus:A1
py indicspec.drafters.bytecomp_table --model qwen3-4b --alpha 2
py indicspec.analysis.costmodel --fit confirm_vllm_4b --test explore_p1_lookup_vllm_4b
py indicspec.drafters.calibrate --run tune_vllm_4b --model qwen3-4b
py indicspec.drafters.calibrate --run tune_vllm_8b --model qwen3-8b --arm-prefix A3-k3
py indicspec.drafters.calibrate --run tune_vllm_gemma4 --model gemma-4-e4b --arm-prefix A1-k8
for m in qwen3-4b qwen3-8b gemma-4-e4b; do py indicspec.drafters.bytecomp_table --model "$m"; done

echo "--- comparison with the committed tables ---"
bad=0
for f in results/tables/*; do
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1; then echo "NEW (untracked)  $f"; continue; fi
  if git diff --quiet -- "$f"; then echo "same      $f"; else echo "CHANGED   $f"; git diff --stat -- "$f" | head -1; bad=1; fi
done
exit $bad
