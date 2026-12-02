# Running the core experiments on a data-centre GPU

All results so far come from one RTX 5090 Laptop GPU (24 GB, 175 W, WSL2). Ratios between drafters, languages and
models are the findings; absolute words/s are laptop-specific. This guide reruns the paper's core experiments on
another GPU (A100, H100, L40S, ...) so the README and paper can report both.

**Status: pending.** No data-centre results yet. When a run finishes, its tables land in `results/tables/<tag>__*.json`
and the README's "Data-centre results" note is updated.

## What it reruns

| Stage | Experiment | Decision | Laptop result it checks |
|---|---|---|---|
| `capacity` | Qwen3-4B vs Gemma 4 E4B, plain and tuned copier, 6 languages, 1–96 users | D-041 | Gemma 2.4–3.0× Dravidian GPU words/s at 96 users (C106) |
| `swap` | same weights, two vocabularies: Qwen3-4B and OpenHathi-7B vs + 24,000 Indian words | D-042, D-044 | tokens/s 0.96–1.01×, 2.2–2.9× Telugu words/s (C109, C115) |
| `xfam` | 7 models / 4 families at fixed answer length, 1–64 users | D-044 | capacity ranks with tokens per word (C114, C116) |
| `poisson` | random arrivals at 4 / 8 / 12 requests/s | D-043 | first-token p90 4–7 s vs ≤ 0.22 s (C113) |

Settings are identical to the laptop runs (same configs; only the run names get a `<tag>__` prefix). The Qwen3-4B
swap is rebuilt untrained (`scripts/build_swap.py`): the per-token cost does not depend on training, so its
tokens/s ratio is comparable; its words/s gain uses the tokens-per-word ratios of C92.

## Steps (Linux, one GPU, about 6–8 hours on an H100)

```bash
git clone https://github.com/pratx1906/indicspec && cd indicspec
bash env/install_engines.sh all          # vLLM 0.34 and SGLang in separate venvs (+ CPU venv)
uv sync --extra analysis --extra data && make data   # rebuild the benchmark, verify checksums
huggingface-cli login                    # Gemma 4 and some models need accepted licences
bash scripts/datacenter_run.sh h100      # or: bash scripts/datacenter_run.sh h100 capacity swap
```

- Models are downloaded at pinned revisions (`scripts/fetch_models.py`, about 90 GB).
- The run is resumable: rerun the same command after an interruption.
- Log: `~/.cache/indicspec/logs/datacenter_<tag>.log`. Results: `results/raw/<tag>__*` (append-only) and
  `results/tables/<tag>__*.json`.
- Sweeps refuse to start below 140 W of enforced GPU power (`min_enforced_power_w`) and never spill GPU memory into
  system RAM (VRAM guard).
- On the laptop, WSL memory was capped after a crash. A server with 128 GB+ RAM needs no cap; the RAM watchdog
  (`scripts/mem_guard.sh`) can still be run alongside.

## After the run

1. Add one CLAIMS row per stage (`docs/CLAIMS.md`), status `MEASURED (exploratory)`, with the GPU name.
2. Compare the ratios with the laptop rows listed above. The findings hold if:
   - Gemma's Dravidian lead stays ≥ 2× at 96 users;
   - the swap tokens/s ratio stays ≥ 0.9;
   - the Qwen3-4B + copier first-token p90 under 8–12 requests/s stays far above Gemma's.
3. Update the README "Data-centre results" note and the paper (one table: laptop vs data-centre ratios).
