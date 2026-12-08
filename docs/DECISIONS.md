# Decisions log

Short entries: decision · alternatives · reason · evidence. Newest last.

### D-001 (2026-11-25) Repository location and execution split
- **Decision:** the repository lives in the owner's Windows folder (`Desktop\Inference`); GPU engines
  (vLLM, SGLang) run inside WSL2 Ubuntu 24.04, reading the repo through `/mnt/c`. Engine and CPU
  venvs live on the WSL ext4 filesystem under `~/.cache/indicspec/`.
- **Alternatives:** repo inside WSL home (faster I/O, but the owner asked for this folder); native
  Windows engines (vLLM and SGLang do not support native Windows).
- **Reason:** owner's instruction + engines are Linux-only. Venvs on ext4 avoid slow `/mnt/c` I/O.
- **Evidence:** `env/probe.json`; `wsl -l -v` shows Ubuntu-24.04 on WSL 2; `nvidia-smi` in WSL sees the GPU
  with compute capability 12.0.

### D-002 (2026-11-25) Makefile runs under WSL/Linux
- **Decision:** `make` targets assume GNU make + bash (WSL/Linux/CI). Windows users can run the same
  commands with `uv run …` directly (documented in README).
- **Alternatives:** a Python task runner (`nox`, `invoke`); `make` for Windows.
- **Reason:** the spec names a Makefile; `make` is present in WSL and on CI runners, absent on Windows.

### D-003 (2026-11-25) CPU environment manager
- **Decision:** `uv` with `pyproject.toml` + `uv.lock`; Python ≥3.11 (host has 3.12 on both Windows and WSL).
  Engine environments are separate (D-001) and get their own lock/requirements files under `env/`.
- **Reason:** spec §6.2 asks for a lock-file-based manager; uv 0.13.1 is installed on both sides.

### D-004 (2026-11-25) Local git identity
- **Decision:** repo-local `user.name`/`user.email` set for the owner; no remote configured. Nothing is
  pushed without the owner's approval (spec §0 rule 6).

### D-005 (2026-11-25) Licence deferred
- **Decision:** no `LICENSE` file yet; the owner chooses after the dependency/data licence review (spec §6.1, §13.1.3).

### D-006 (2026-11-25) Token-class scheme refined
- **Decision:** classes are those of the spec plus `BYTE_INVALID` (bytes 0xC0, 0xC1, 0xF5–0xFF and other
  malformed sequences that never occur in well-formed UTF-8). A token that starts with continuation bytes
  is `BYTE_FRAGMENT_CONT` even if it also ends incomplete (flag `ends_incomplete` keeps that). `CHAR` /
  `MULTI_CHAR` count Unicode scalars after stripping whitespace (a leading BPE space does not make a
  token multi-character); combining vowel signs are separate scalars, as the spec's definition requires.
  Tokens whose non-whitespace scalars are all ASCII or Unicode punctuation/symbols (P*, S*) are
  `ASCII_OR_PUNCT` (so the Devanagari danda `।` is punctuation, not `CHAR`).
- **Alternatives:** grapheme-cluster-based CHAR (closer to what readers perceive as a "letter"); kept as a
  possible secondary analysis.
- **Reason:** single-byte tokens 0xF5–0xFF exist in any byte-level vocabulary but can never be generated
  in valid text; folding them into fragment classes would bias per-class rates.
- **Evidence:** `src/indicspec/tokens/classes.py`, tests in `tests/unit/test_token_classes.py`.

### D-007 (2026-11-25) Scope after novelty re-check — pending owner confirmation (G0 / §13.1.2)
- **Finding:** [R-PHRASE] (arXiv 2611.12464, 9 Nov 2026) reports speculative speed-ups on Qwen3-4B for
  Telugu, Kannada and Hindi (HF `generate()`, A5000/T4, a new phrase-level method). [R-SARVAM-EAGLE] is a
  public EAGLE-3 head trained on all four Dravidian languages, but for Sarvam-30B. [R-DICTSPEC] is an
  n-gram dictionary drafter for high-fertility scripts (Ukrainian/Crimean Tatar). See [NOVELTY_LOG.md](NOVELTY_LOG.md).
- **Proposed differentiation (unchanged core):** comparison of *existing* drafter families (pruned-vocab
  EAGLE-3, full-vocab DFlash, n-gram) in production engines under load, on all four Dravidian languages +
  Hindi + English with parallel content, plus the byte-fragment mechanism analysis. None of the found work
  covers that combination (as of 2026-11-25, search-based). Claims of "first" are dropped; R-PHRASE and
  R-DICTSPEC are cited and, where feasible, R-DICTSPEC becomes a comparison arm for A2.
- **Status:** awaiting owner confirmation before WS1 engine bring-up spends GPU time.

### D-008 (2026-11-25) FLORES leakage for arm A4
- **Decision:** the SwitchXDDD head (A4) self-reports training on FLORES-200 data (C27). A4 results on
  FLORES-derived prompts are reported separately and flagged; A4's headline comparison uses non-FLORES
  tasks (XQuAD-IN, Belebele, Aya, IN22).
- **Reason:** train/test overlap inflates acceptance.

### D-009 (2026-11-25) Initial data-source plan (from [research/data_sources.md](research/data_sources.md))
- Translation: FLORES devtest via `google/IndicGenBench_flores_in` (CC-BY-SA-4.0, ungated).
- QA: `google/IndicGenBench_xquad_in` (CC-BY-SA-4.0, human-translated, parallel).
- Summarisation: passages of `facebook/belebele` (CC-BY-SA-4.0, parallel; card: test use only).
- Chat: `CohereLabs/aya_evaluation_suite` `dolly_machine_translated` (Apache-2.0; NLLB-translated → translationese risk, flagged).
- Held-out domain: `ai4bharat/IN22-Conv` (CC-BY-4.0, **gated** → needs owner's HF token).
- Policy: ship builder scripts + checksummed MANIFEST, not raw text. Licences to be re-verified when builders run.

### D-010 (2026-11-25) Owner feedback on candidate additions N1–N4
- **Adopted:** (a) coverage-split acceptance (in- vs out-of-draft-vocab positions) is the primary,
  confirmatory mechanism test; out-of-vocab acceptance is 0 by construction, so only in-vocab acceptance
  across languages is informative. (b) Vocabulary grafting (N1) is exploratory only: EAGLE-3's `lm_head`
  is its own tensor after its own norm (A3 checkpoint has `lm_head [32000, 4096]`), so copied target rows
  may not align; a row-alignment pre-check runs first. (c) UTF-8 mask (N2) is replay-first; engine
  patching remains ask-first. (d) Per-character and words-per-KV metrics adopted; energy adopted after the
  counter was verified (C30). (e) #4/#5 folded into WS1/WS4.
- **Partly disagreed:** "for DFlash a mask can only truncate". DFlash produces logits for every block
  position in one pass, unconditioned on the drafted neighbour, so after picking position i−1 the mask
  can re-pick the best *valid* token at position i. That can add accepted tokens, not only save verify
  work. Both variants will be simulated; the replay decides.
- **Clarification:** the "32,000 of 151,936 undraftable" statement came from a search excerpt of
  R-PHRASE (arXiv 2611.12464, Qwen3-4B). It agrees with our own reading of the A3/A4 configs (C26).
- **Evidence:** this file; [PLAN.md](PLAN.md); C30–C31.

### D-011 (2026-11-25) Owner approval: model downloads and engine installs
- **Decision:** the owner gave explicit approval (chat, 2026-11-25) to download Qwen3-8B (~16 GB, above the
  10 GB single-step limit of spec §0 rule 6) and Qwen3-4B, and to install the vLLM and SGLang environments.
- **Where:** WSL HF cache `~/.cache/huggingface/hub`, at the revisions pinned in `configs/models.yaml`.

### D-012 (2026-11-25) Datasets stored on D:\ (owner instruction)
- **Decision:** passive dataset storage lives on `D:\indicspec-data` (WSL: `/mnt/d/indicspec-data`):
  `raw/` for downloaded source datasets (the repo's `data/raw` becomes a directory junction to it) and
  `generated/` for large generated data (target generations, hidden states for any WS5b training).
  Small frozen artefacts (`data/MANIFEST.json`, builders) stay in the repo; `data/bench/*.jsonl` stays
  in the repo folder (gitignored, small).
- **Not moved:** model weights stay in the WSL ext4 HF cache, because serving reads them at load time
  and `/mnt/*` I/O from WSL is slow. Engine venvs stay on ext4 for the same reason.
- **Reason:** owner instruction; D: has ~485 GB free.

### D-013 (2026-11-25) WS2 benchmark builders: what the real files required
- **Decision:** `python -m indicspec.data.build` builds `data/bench/{translation,translation_xx2en,qa,
  summarisation,chat}.jsonl` from four ungated sources pinned in `configs/data_sources.yaml`
  (Flores-IN `f8650438`, XQuAD-IN `32026f0b`, Belebele `7899cdfa`, Aya eval suite `e69f652e`).
  `data/bench/*.jsonl` is gitignored; `data/MANIFEST.json` (sha256, counts, source revisions, raw-file
  sha256, licences, tokenizer hashes) is committed. `--verify` rebuilds and compares checksums.
- **Deviations from the D-009 / research plan, found by inspecting the downloaded files:**
  1. Flores-IN files have **no row ids** and each `flores_{a}_{b}_test.json` has its own order. Rows are
     aligned by the whitespace-normalised English sentence (1012 unique, identical across all ten files).
     `en→xx` targets and `xx→en` sources differ only in whitespace (0 mismatches after normalisation).
  2. Translation items are not single sentences: devtest sentences are grouped by the Belebele passage
     that contains them (coherent 1–6 sentence text, longer outputs): 220 items, 767 of 1012 sentences;
     the 245 sentences in no Belebele passage are unused. Row `lang` = output language: Indic cells are
     en→L; the English cell is L→en with the source language rotated over items (44 each). Both directions:
     a second task `translation_xx2en` (5 Indic langs, same item ids and splits).
  3. Belebele passages come from FLORES dev (267) or devtest (220); one matched neither and is excluded.
     Summarisation uses only the **dev** passages, so it shares no sentence with translation (tested).
  4. Belebele `data/README` names a `split` column that the HF jsonl files lack; `link` is unique per
     passage in our six files and is used as the key.
  5. Aya `dolly_machine_translated` uses ISO 639-3 codes (`eng, hin, tam, tel, kan, mal`) plus a `script`
     column, not FLORES codes; 200 ids per language, `source_id` identical across languages.
  6. XQuAD-IN: test file only (1190 questions, 240 passages, ids identical in all six). One question per
     passage (seeded) → 240 items; prompt asks for the answer plus a 2–4 sentence explanation.
  7. **NFC:** the Qwen3 `tokenizer.json` normalizer is `NFC`, so token ids always encode NFC text.
     The builder stores NFC prompts/reference text (365 rows changed, all Indic: e.g. U+095B → U+091C
     U+093C) so `n_chars` counts exactly the tokenised text and `decode(ids) == text`.
- **Prompt language:** instructions are English for every cell (no human-made in-language templates;
  we do not machine-translate them ourselves). Content is in-language. Chat uses the Aya `inputs` as is.
- **Splits:** item-level, sha256-seeded (seed 20261125): pilot 10 %, tuning 20 %, report rest, cap 200
  (no task reached the cap). Pilot items carry all six languages. `heldout` is reserved for IN22-Conv.
- **Script sanity (tests):** letters/marks only (L*, M*); every non-English row ≥ 0.3 in its block, and
  per (task, lang) ≥ 98 % of rows ≥ 0.8 with median ≥ 0.9. A flat per-row 0.8 rejects correct rows:
  the lows are untranslated Latin named entities (e.g. "George W. Bush" in Telugu 0.70, wine grape names
  in Hindi chat 0.38). Observed: 14 of 5735 non-English rows < 0.8.
- **Flags:** `flores_derived` (translation, translation_xx2en, summarisation) for D-008; `translationese`
  for Aya Indic rows. Fixed-output-length variant = `generation_variants.fixed_length`
  (`fixed_output_tokens: 256`, `ignore_eos: true`) in the config; prompts are shared.
- **Observed lengths (Qwen3):** ~10 tokens per word in ta/te/kn/ml FLORES text; longest prompts are
  chat `dolly_mt:177` (11.3k tokens in te) and QA (≤ 5.0k). Engine `max_model_len` must allow this or
  the harness must filter by `n_prompt_tokens` (record which).
- **Owner items:** (a) IN22-Conv held-out (gated) → `build_heldout_in22_conv` TODO hook; (b) Belebele card
  says "test set, not for training or validation": our `tuning` split tunes decoding settings (draft
  length), not model weights; confirm acceptable or move tuning to non-Belebele tasks; (c) IndicGenBench
  canary asks no LLM pre-training use (we do none).
- **Tooling:** new optional extra `data` (transformers, jinja2, pyarrow); `make sync` installs it.
- **Evidence:** `data/MANIFEST.json` (`tasks.*` stats), `tests/data/test_bench_data.py`,
  `tests/unit/test_data_build.py`.

### D-013b (2026-11-25) Grafting (N1) after the pre-check
- **Decision:** naive row-copy grafting is dropped (C36). Grafting via a closed-form ridge map
  (target row → draft row space) stays as an **exploratory** replay experiment for A3 only (C37), with
  the caveat that the map is validated on in-vocab tokens and must extrapolate to Dravidian leads.
- **Primary mechanism test is unchanged:** coverage-split acceptance (D-010). C35 already predicts
  that A3/A4 acceptance runs on Dravidian text are cut at every character start.

### D-014 (2026-11-25) VRAM policy: full use, no OOM, no spill (owner rule)
- **Decision:** engines may use most of the GPU, but (1) a pre-flight check refuses to launch unless the
  engine budget fits in *currently free* VRAM minus 512 MiB; (2) runs whose telemetry peak reaches
  `total − 512 MiB` are flagged invalid (signature of Windows/WSL sysmem fallback); (3) no CPU offload
  or swap options are ever passed. Implementation: `src/indicspec/harness/gpu_guard.py`.
- **Not done:** changing the driver's "CUDA sysmem fallback policy" — a system-level GPU setting that
  is ask-first (spec §0 rule 6). Owner may choose to set it to "prefer no sysmem fallback".
- **Evidence:** idle desktop uses ~1.6 GB of the 24,463 MiB (nvidia-smi, 2026-11-25).

### D-015 (2026-11-25) Engine memory settings for 24 GB (from the first smoke failures)
- **Finding:** vLLM 0.34.0, Qwen3-8B + EAGLE-3 head (A3) at `gpu_memory_utilization=0.85` and default
  `max_num_seqs` left 0.35 GiB for KV cache; one 4,096-token request needs 0.58 GiB → engine refused
  to start (results/raw/smoke/smoke-vllm-A3-qwen3-8b-20261125T183806/server.log).
- **Decision:** for every arm (A0 included, so comparisons stay matched): `max_num_seqs` /
  `max-running-requests` = 32 (the highest concurrency in the design, §8.2), and the memory fraction
  defaults to the VRAM guard's maximum safe value (free VRAM − 512 MiB) instead of a fixed 0.85.
- **Also fixed:** A4 drafter revision pinned (`72072c42…`); unpinned revisions cannot resolve offline.

### D-016 (2026-11-25) Gate G0 (feasibility): PASS, with caveats
- **Evidence:** docs/ENGINE_STATUS.md (generated from results/raw/smoke). vLLM 0.34.0 runs A0, A1, A3,
  A4, A5 (Qwen3-8B; A0/A1/A5 also on 4B). SGLang 0.5.23 runs A0, A1, A4, A5 (4B and 8B); A3 is not
  faithfully supported on SGLang (speculators format + `norm_before_residual`, see ENGINE_STATUS).
  Both a pruned-vocabulary EAGLE-3 arm (A3, A4) and DFlash (A5) run on this laptop in at least one engine.
- **Novelty part of G0:** partial prior work found (R-PHRASE, R-SARVAM-EAGLE, R-DICTSPEC); owner was told and
  the differentiated scope (D-007) was accepted on 2026-11-25 ("go ahead").
- **Caveats to resolve before measurement:**
  1. SGLang A5 on 4B peaked at 23,945 MiB, 6 MiB under the guard ceiling — raise SGLang headroom for
     measured runs (DFlash adds draft buffers).
  2. SGLang spec metrics are not yet captured per request (only vLLM's are); add SGLang native metrics.
  3. Smoke English τ for A5 on Qwen3-8B is 2.38 (one prompt, 64 tokens) vs the authors' reported ~4.9 mean —
     WS1.6 must check DFlash settings (draft length, thinking mode, attention backend) on English before
     any comparison, so DFlash is not run mis-configured.
- **Smoke τ by language (one prompt each — not results):** A3 en 2.82 / hi 1.33 / ta 1.07 / te 1.03 /
  kn 1.02 / ml 1.05; A4 en 1.50 / hi 1.86 / Dravidian 1.05–1.19; A5-8B en 2.38 / hi 1.57 / Dravidian 1.15–1.64.

### D-017 (2026-11-25) Licence: Apache-2.0 (owner decision)
- Code under Apache-2.0 (official text from the GitHub licences API). Third-party benchmark text is not
  redistributed; builders + checksums only (D-009). Contributor-facing files removed: single-maintainer project.

### D-018 (2026-11-25) Laptop power mode: discard throttled pilot, add a power guard
- **Finding:** with Armoury Crate / Windows plan "Silent" the enforced GPU power limit was 55 W; under load the
  SM clock median was 277 MHz of 3,090 (`sw_power_cap` on every busy sample). The limit changed to 150 W during
  the pilot, so arms would have run under different power states. After the owner switched modes, a 20 s bf16
  matmul load reached the GPU's 175 W maximum at 2.14–2.30 GHz (`scripts/gpu_load_test.sh`).
- **Decision:** the partial pilot is archived under `results/raw/_discarded/` (never used). Every sweep now
  records the enforced power limit, Windows power plan, clocks and throttle reasons at start and per cell, and
  refuses to start below `min_enforced_power_w` (140 W in all configs). Owner keeps the laptop on the AC
  adapter in the performance mode for all measured runs.

### D-019 (2026-11-25) Pilot complete; pre-registration frozen
- **Evidence:** `results/raw/pilot_vllm_4b` (A0, A1, A5; 162 cells) and `results/raw/pilot_vllm_8b` (A0, A3, A4, A5;
  144 cells), 0 failed requests, enforced power 175 W, max 87 °C. Noise tables: `results/tables/pilot_vllm_*_noise.csv`.
- **Decision:** `docs/PREREG.md` frozen with 100 prompts × 3 repeats per cell, H1–H4 thresholds, gates G1–G3,
  thermal/power/VRAM/failure rules and the draft-length tuning grid. It discloses that pilot effect sizes for all
  languages were visible when margins were chosen; confirmatory analysis reads only the `report` split.
- **Pilot observations (exploratory, not results):** A3 English 2.46 vs Dravidian 1.15–1.20; A4 Hindi 2.01,
  English 1.49 (matches its card's self-report); A5 English ~3.0 vs Dravidian 1.27–1.74 (4B: 1.46–2.14) and
  speed-up below 1.0 on Dravidian at 16 users (4B); A1 English 1.35 vs Dravidian 2.6–2.9.

### D-020 (2026-11-26) Draft-length tuning result (tuning split, frozen rule)
- **Evidence:** `results/raw/tune_vllm_{4b,8b}`; grids `results/tables/tune_vllm_{4b,8b}_grid.csv`.
- **Decision (mechanical, PREREG §5):** 4B: A1 k=8 (geometric-mean speed-up 2.71; k4 2.23, k2 1.83), A5 k=15
  (1.58; k7 1.46). 8B: A3 k=3 (1.14; k5 1.08), A4 k=3 (1.16; k5 1.08), A5 k=15 (1.36; k7 1.24).
  `configs/confirm_vllm_{4b,8b}.yaml` were generated by `analysis.tuning --write-config`.

### D-021 (2026-11-26) Greedy-equality gate failure explained as bf16 numerics; PREREG Amendment 2
- **Finding:** the overnight chain stopped at the 4B gate (02:24); the 8B gate also failed every drafter arm.
  Diagnostics show the failure is a property of the frozen threshold, not of the drafters: the 0.1 near-tie
  threshold is below one bf16 logit step (0.125); drafter divergences always pick the target's rank-2/3
  candidate; the plain target diverges just as often when only its batch shape changes (details in
  PREREG Amendment 2, claims C49–C51).
- **Decision (owner-approved):** PREREG Amendment 2 replaces the near-tie rule (top-3 and gap ≤ 1.0). All arms
  pass under it. Confirmatory sweeps may start; divergence rates are reported beside every speed-up. Follow-up:
  make `harness/equality_gate.py` record top-k and apply the amended rule directly.

### D-022 (2026-11-27) Qwen3-4B confirmatory sweep complete; verdicts recorded as computed
- **Evidence:** `results/raw/confirm_vllm_4b` (324 cells, 32,400 requests, 0 excluded, enforced power 175 W),
  run 03:26–10:16; verdicts `results/tables/confirm_vllm_4b_verdicts.json` (claims C52–C55).
- **Verdicts:** H2 inconclusive (n-gram confirmed, DFlash falsified), H3 inconclusive (same split), H4 confirmed,
  G1 YES, G2 NO. Verdicts are reported exactly as the frozen rules produce them, including G2's joint rule
  failing because the n-gram arm has no gap to explain; no rule is changed after seeing these data.
- **Operational:** the 11:00 hard stop fired at 11:10 because one long `sleep` drifted under WSL2;
  `scripts/run_until.sh` replaces it with a wall-clock check every 20 s. `confirm_vllm_8b` was stopped after 16
  of its 288 cells and resumes by cell (rows are written only when a cell completes).
- **Exploratory additions:** `analysis/breakdown.py` (by task, energy, token class; C56) and two README figures.

### D-023 (2026-11-27) Cross-engine check on SGLang; SGLang NGRAM drafts across requests
- **Evidence:** `results/raw/xengine_sglang_4b` (A0, A1, A5; tuning split, same 50 items per language as
  `tune_vllm_4b`; concurrency 1 and 16) and `results/raw/xengine_sglang_4b_flush` (A0, A1 with a cache flush
  before every cell); tables `results/tables/xengine_sglang_4b{,_flush}.csv` (claims C57–C58).
- **DFlash reproduces across engines:** SGLang acceptance length is within 0.04 of vLLM's in every language
  (en 2.72 vs 2.76, ml 1.39 vs 1.42), with the same language ordering and the same collapse under load.
- **Finding (benchmark pitfall):** SGLang's NGRAM drafter keeps one corpus of every earlier request on the server
  (`speculative/ngram_worker.py`, reset only by `POST /flush_cache`). Without a flush, a cell drafts from an earlier
  cell's outputs for the same prompts: English n-gram acceptance 4.70 and speed-up 3.80× vs 1.22 / 0.97× after a
  flush. Tamil, the only language whose 1-user cell ran before its 16-user cell, is unchanged by the flush
  (1.78× vs 1.77×), which isolates the cause. vLLM's n-gram proposer reads only the current request, so the
  vLLM results (pilot, tuning, confirmatory) are unaffected.
- **Decision:** the sweep now calls the engine's `flush_cache_endpoint` before every cell (SGLang default, recorded
  per cell as `cache_flushed`). The unflushed A1 numbers are kept as evidence of the pitfall and never used.

### D-024 (2026-11-27) Tooling for reproducibility, raw-log size and the 8B finish

- **Reproduce check:** `scripts/reproduce.sh` rebuilds every table derived from raw logs (pilot, tuning,
  confirmatory, breakdowns, cross-engine) and compares each with the committed copy via `git diff`. The
  cross-engine tables, first produced by a one-off script, now come from `indicspec.analysis.xengine`.
- **Raw-log size:** request logs reach 51–59 MB per block (GitHub warns above 50 MB). Readers now accept
  `requests.jsonl` and/or `requests.jsonl.gz` (`indicspec.rawio`). Writing gzip is opt-in per sweep
  (`compress_raw: true`) and is **not** enabled for `confirm_vllm_8b`, so that run stays in one format.
  `scripts/pack_raw.sh` can compress a finished run losslessly (SHA-256 checked before the plain file is
  removed); it has not been applied to any committed run.
- **8B finish:** `scripts/finish_8b.sh` runs the joint confirmatory analysis (4B + 8B), the 8B breakdowns,
  the figures and a Markdown digest (`indicspec.analysis.digest`, numbers copied from the verdicts, not
  recomputed). Updating CLAIMS/README and committing stay manual.
- **New exploratory figures:** `confirm-tasks` and `confirm-energy` (claims C56, C59). C59 also corrects C56's
  per-word n-gram energy range to 0.72–0.84×.
- **`run_until.sh` fix:** at the deadline the sweep exits first, and the script then killed its own watchdog
  while it was still inside `stop_sweeps.sh`, leaving the vLLM server holding 23.7 GB (seen on a 30-minute 8B
  resume test, 16:30). The script now waits for the watchdog after a deadline stop; verified with a dummy sweep.
  The test added 7 valid 8B cells (23/288); 1-user cells take 3.5-8.5 min, 8-user cells 0.5-1.5 min.
- **Graceful stop (owner request, 2026-11-27):** a deadline no longer kills the cell in progress. `run_until.sh`
  now waits for the running cell to finish (new line in any `cells.jsonl`; cap +20 min), then stops;
  `stop_after_cell.sh` does the same for an already-running sweep. Used at 20:15 (cell finished 29 s later; 69/288
  cells) and verified with a dummy sweep.

### D-025 (2026-11-28) Cross-model quick test (exploratory): the tokenizer drives the n-gram language pattern

- **Why:** every result so far used one tokenizer (Qwen3 = Qwen2.5). The owner asked whether the pattern
  holds for other open models, including Indian-built ones, and for FrontiersMind's Lumma/Nandi.
- **Protocol (not pre-registered; never used for verdicts):** tuning split; the same items in every
  language (first 10 per language that fit the model's context); greedy; 128 new tokens; one user;
  no speculation vs vLLM's n-gram drafter (k=8, lookup 2–5, as tuned arm A1.k8); a repetition score
  (share of repeated 4-grams) to flag looping models. Tokens per word on tuning-split reference texts.
  Answer quality (C63): 20 items per language, up to 1,024 new tokens, QA accuracy, chrF vs
  references, share of output in the expected script, truncation. Scripts `scripts/quick_models.py`,
  `quick_models_hf.py`, `quick_quality.py`, `crossmodel_summary.py`; raw rows `results/raw/quick_models/`.
- **Kept (8):** Qwen3-4B and Qwen3-0.6B (reference), Gemma 4 E4B, Sarvam-1, Navarasa-2.0 (Gemma-7B +
  Indic data), Tamil-LLaMA-7B, OpenHathi-7B, FrontiersMind Lumma-0.6B; Sarvam-105B/30B tokenizer only.
- **Excluded, with reasons** (raw rows kept; cached weights deleted): Bharat-Tiny-LLM-v2 (repetition
  0.54–0.95, so its speed-ups measure looping), Pragna-1B, Project Indus, Llama-2-7B base and
  Malayalam-LLaMA (repetition 0.3–0.7 in several languages), Ganga-2-1B (5x speed-up with tau 6.7: the
  output echoes the prompt), Gemma 4 E2B (same tokenizer as E4B), Qwen2.5-1.5B (its twin Bharat-Tiny
  is unusable, so the data-only comparison is lost), Nandi-Mini-150M (same tokenizer as Lumma, 150M),
  Krutrim-1 (its MPT config fails validation in transformers 5.22), BharatGen Param-1, Airavata and
  Gemma-7B (licence not accepted on the account).
- **FrontiersMind:** Lumma/Nandi do not load in vLLM 0.34 (its Transformers backend has no factorised
  output head `lm_head_proj`; SGLang's fallback is the same design). They ran in transformers with
  prompt-lookup decoding (draft 8, n-grams up to 5), with Qwen3-0.6B through the same path as the
  reference; only ratios within that engine are compared. Their remote code was read before running
  (imports torch and transformers only). Their public claim (Lumma 2.21 tokens per word vs
  Sarvam-105B 2.35 on 11 languages) is consistent with ours on 5 (2.12 vs 2.40).
- **Findings** (C60–C63): tokens per Dravidian word range from 2.3 (Lumma) to 15.7 (OpenHathi), with
  Qwen3 at 11.7; the n-gram drafter's Dravidian advantage over English shrinks as the tokenizer
  improves, including within single models (Tamil-LLaMA gains least on Tamil, OpenHathi least on
  Hindi). So the confirmatory n-gram result (C53) is largely a property of the Qwen tokenizer.
- **Answer quality changes what can be read from the speeds** (C63): only Qwen3-4B, Gemma 4 and Navarasa
  answer reliably in the right language. Lumma, Sarvam-1 (base), OpenHathi (base) and Tamil-LLaMA (outside
  Tamil) often echo the English prompt or switch script, which also inflates n-gram speed-ups. The
  tokenizer conclusion rests on the three reliable models (monotone: 11.7 -> 5.1 -> 3.0 tokens per word,
  Dravidian-vs-English n-gram advantage 2.16 -> 1.67 -> 1.07); Lumma's tokenizer result (C60) stands, its
  speed result (C62) does not without a fix to its answers.
- **Scope:** 10–20 items per language, one GPU, short outputs: a direction, not a confirmatory result.

### D-026 (2026-11-28) Exploratory sampled-decoding and long-answer sweeps (Qwen3-4B), set before the data
- **Why:** the confirmatory design is greedy with 256 new tokens (PREREG). Production serving usually samples,
  and 256 tokens is ~200 English words but only ~20 Dravidian words, so the confirmatory speed-ups may
  describe only the start of Indic answers. Both gaps are listed in the README limitations.
- **What:** two exploratory runs on the report split with the tuned confirmatory arms (A0, A1 k8, A5 k15),
  1 and 8 users, 1 repeat. `explore_sampled_vllm_4b`: temperature 0.7, top_p 0.8, top_k 20 (Qwen3's
  non-thinking recommendation), 256 tokens, 50 prompts per cell. `explore_long_vllm_4b`: greedy, 1,024 tokens,
  25 prompts per cell. `sweep.py` now merges a run-level `request_extras` into the request body (needed
  for top_p/top_k). Analysis: `indicspec.analysis.pilot` (paired bootstrap CIs).
- **Status:** exploratory; cannot change any PREREG verdict. Queued after the 8B run
  (`scripts/explore_after_8b.sh`, graceful deadline 23:30).
- **Outcome (2026-11-28, C68–C69):** both runs complete (36/36 cells each, 0 errors). Sampling leaves acceptance
  and the language pattern essentially unchanged (an early cell-total comparison suggested lower n-gram gains;
  that compared two different speed estimators and was wrong). Longer answers raise every drafter's gain
  (n-gram Dravidian 3.7–4.4× at 1 user) and keep the gap: DFlash still slows Kannada and Malayalam at 8 users.

### D-027 (2026-11-28) Qwen3-8B confirmatory sweep complete; final pre-registered verdicts
- **Run:** `confirm_vllm_8b`, 288/288 cells (4 arms × 6 languages × 4 concurrencies × 3 repeats), run over several
  sessions with cell-safe graceful stops (D-024); 0 failed cells. The analysis excluded 7 baseline (A0)
  cells under the pre-registered VRAM rule (§5: peak at total − 512 MiB); every affected cell keeps ≥ 2 of 3
  repeats, and PREREG requires discarding, not rerunning, for this rule.
- **Verdicts over both models (C64–C67):** H1 confirmed (both pruned EAGLE-3 heads, all four Dravidian
  languages). H2, H3 inconclusive (n-gram confirmed, DFlash falsified on both sizes). H4 inconclusive (4B
  confirmed; 8B DFlash mixed, Malayalam slower than no speculation even at one user). G1 YES, G2 NO.
- **Reading:** each pruned EAGLE-3 head speeds up only the language its vocabulary was built for (English head:
  en 1.95×; Hindi/Gujarati head: hi 1.75×) and gives ~1.0× on Dravidian text at one user, slower under load.
- **Next:** exploratory sampled and long-answer runs (D-026), then a combined report replacing the interim 4B note.

### D-028 (2026-11-28) Convergence audit and a sequential thinking-mode study, set before its data
- **Convergence audit** (`python -m indicspec.analysis.convergence`, `results/tables/convergence*.csv`): for
  every speed measurement in the repo, the 95% CI half-width relative to the estimate and the drift of the
  running estimate (50–100% of items). Every Dravidian/English contrast in the confirmatory and D-026 runs
  has a CI excluding 1, and no running estimate drifts by more than 9.2%. Per-cell precision of ±5% is not
  reached for many n-gram cells (task mix makes speed-ups vary by item; it would need 150–350 items), and the
  cross-model quick test (10 items) is far from it (±25–50% per cell). There, Qwen3 vs Gemma 4 is separated
  but Qwen3 vs Navarasa is not; a top-up to ~40 items per language for the four reliable models is approved.
- **Correction (C68):** a paired, item-by-item comparison shows sampling trims the n-gram copier's
  Dravidian advantage at 8 users to 0.82 [0.79, 0.86] of its greedy size; one-user results are unchanged.
  The earlier "changes almost nothing" wording is replaced.
- **Thinking-mode study design:** Qwen3-4B, thinking on (the empty think block removed from the same
  prompts; `thinking: true` in the sweep), Qwen3's thinking sampling (temperature 0.6, top_p 0.95, top_k 20),
  up to 2,048 new tokens, arms A0/A1 k8/A5 k15, 1 and 8 users. Items are confirm_vllm_4b's own, in its order
  (`prompt_pool`), restricted to those that fit 2,048 prompt tokens in every language (97 of 100), so each
  item is paired with its thinking-off measurements. Stage 1: 16 items. Primary comparison: the paired on/off
  speed-up ratio per language and the Dravidian/English contrast on vs off; secondary: acceptance length for
  the reasoning and answer parts (vLLM per-step counts split at `</think>`), reasoning share, finish rate,
  reasoning language. Stopping rule: a (language, concurrency) group has converged when the on/off ratio's
  CI half-width ≤ 5% and the speed-up's running drift ≤ 5%; otherwise the next stage adds the next items for
  the unconverged concurrencies (`indicspec.analysis.thinking --plan`), capped at 40 items per language.
  A first attempt (`explore_thinking_vllm_4b`, 1 cell) drew items outside confirm_vllm_4b's set and is
  superseded; its cell stays in the raw logs.
- **Outcome (2026-11-28, C70–C71):** stage 1 (16 items) left every group above the 5% precision target
  (needing 130–360 items), so stage 2 added 24 items to the 40-item cap; no further stage. All running
  estimates are stable (drift ≤ 4.9%); per-language on/off ratios are ±5–16%, while the language contrasts are
  decided (CIs exclude 1; stage-1 direction unchanged). Qwen3 reasons in English for Indian-language prompts,
  so the reasoning half of the output carries no token tax: the n-gram copier's Dravidian advantage falls by a
  third and DFlash's Dravidian deficit shrinks. Thinking-off conclusions describe answer text; for reasoning
  workloads the drafter ranking moves toward the learned drafter.
- **Cross-model top-up (2026-11-28, C72):** Qwen3-4B, Navarasa, Gemma 4 E4B and Sarvam-1 at 40 items per
  language (`scripts/quick_topup.sh`, `scripts/crossmodel_topup.py`). The tokenizer ordering is now
  statistically separated (Dravidian/English n-gram contrast 2.05 > 1.40 > 1.12, CIs disjoint); Navarasa's
  10-item value (1.67) was high and is superseded.

### D-029 (2026-11-28) Sampling-distribution correctness test, design fixed before data
- **Why:** the brief (D4, §9 acceptance list) requires greedy-equality *and* sampling-distribution tests for
  every reported arm. Greedy equality was done (D-021); the sampling test was not, and PREREG does not
  specify one. This entry fixes its design and decision rule before any of its data exists.
- **Design (`indicspec.harness.sampling_test`, `scripts/sampling_test.sh`):** vLLM 0.34, every confirmatory arm
  at its tuned draft length (4B: A1 k8, A5 k15; 8B: A3 k3, A4 k3, A5 k15), a baseline A0 and an independent
  second baseline launch A0b (different server seed) as calibration control. 24 report-split prompts (4 per
  language, same items for all arms), each answered 800 times per arm with Qwen3's non-thinking sampling
  (temperature 0.7, top_p 0.8, top_k 20), no per-request seed, 8 new tokens, 32 requests in flight.
- **Test:** for every prompt and output position 1–8, a chi-square test of homogeneity between the arm's and
  A0's token counts (tokens seen < 10 times across both pooled; a finished sequence counts as `<end>`).
- **Decision rule:** an arm passes if no test is significant after Holm correction over its 192 tests
  (family-wise α = 0.05) and the global test (summed chi-square and degrees of freedom) has p ≥ 0.01. A0b
  must pass, otherwise the test is invalid. The largest total-variation distance is reported as effect size.
  With 800 samples per prompt the test detects per-position distribution shifts of roughly TV ≥ 0.1; smaller
  bf16-level differences (D-021) are below its resolution and are not claimed either way.
- **Outcome of the first run (2026-11-28 23:11): invalid by its own rule.** The calibration control A0b failed
  on both models (4B: 7 Holm rejections, global p < 1e-10, largest TV 0.12 at output position 1; 8B: 8
  rejections). Position 1 comes from prefill alone, so speculation cannot cause this. Diagnosis: within a
  launch the samples are independent (lag-1 agreement equals its independence value, 0.881 vs 0.881) and
  stable (both halves agree), but between launches the first-token probabilities differ (one Kannada
  prompt: 0.73 vs 0.61). With prefix caching, every sample of a prompt reuses one bf16 prefill whose logits
  depend on the batch it happened to run in (the same bf16 effect as D-021, gaps up to 1.0), so each launch
  samples from its own slightly different distribution. The arm-vs-A0 failures (4B A1 5, A5 0; 8B A3 9, A4
  19, A5 3 rejections) are not interpretable as drafter errors. Raw data kept in
  `results/raw/sampling_qwen3-{4b,8b}/`.
- **Follow-up design, fixed before its data:** same prompts, sample sizes, tests and decision rule, with the
  numerical noise removed or averaged out: (a) Qwen3-4B in **float32** (`--dtype float32 --tag fp32`;
  prefix caching kept, since fp32 rounding is ~65,000× finer than bf16), arms A1 k8 and A5 k15;
  (b) Qwen3-8B in bf16 with **prefix caching off** (`--no-prefix-cache --tag nocache`; fp32 8B does not fit in
  24 GB), so each sample gets its own prefill and both baselines average over the same batch noise; arms
  A3 k3, A4 k3, A5 k15. Each run is valid only if its own A0b passes.
- **Deviation (2026-11-28 23:39):** in float32, Qwen3-4B + DFlash lacks KV memory for one 4,096-token sequence
  (needs 1.28 GiB, 0.78 GiB free), so the server refused to start. The 4B fp32 remainder (A5, A0b) runs with
  `--max-model-len 2048`. The longest test prompt is 993 tokens, so this cap changes capacity only, not the
  numerics or the samples; A0 and A1 (collected at 4,096) are kept.
- **Amendment after an independent audit (2026-11-29 00:20), before the remaining follow-up data exists.**
  Data already collected at this point: 4B fp32 A0 and A1; 8B no-cache A0 (A3 in progress). Not yet
  collected: 4B fp32 A5 and A0b; 8B no-cache A3 (partial), A4, A5, A0b. The audit found three faults in the
  original rule: (1) the global test sums 192 chi-squares from positions of the *same* sequences as if
  independent; a permutation check on the A0/A0b data shows it rejects a correct arm ~13% of the time
  instead of 1%; (2) one discrepancy at an early position reappears at every later position, so rejection
  counts overstate evidence; (3) the brief (§9) asks for the *joint* distribution of 2–3-token
  continuations, not per-position marginals. Also, the "TV ≥ 0.1 resolution" sentence above was wrong: the
  first run's own A0 vs A0b difference was TV 0.12, and the shared object under prefix caching is the
  cached prompt KV, not one set of logits.
- **Amended primary rule (applies to the follow-up runs):** per prompt, a chi-square of homogeneity on the
  joint outcome of the first 3 tokens (outcomes seen < 10 times pooled; a pooled group with < 10 merged into
  the rarest kept outcome), with its p-value from 2,000 permutations of the arm/baseline labels of whole
  sequences. Prompts are independent, so the global statistic is the sum over the 24 prompts, with a
  permutation null from independent per-prompt permutations. An arm passes if no prompt is rejected after
  Holm (family-wise α = 0.05 over 24 prompts) and the global permutation p ≥ 0.01; the run is valid only if
  A0b passes. The original per-position rule is still computed and reported (`original_rule`) for every
  run. Interpretation fixed in advance: if a valid run's arm fails, the failure counts as a numerics effect
  only if every rejected prompt's divergence sits at positions where A0's top-2 log-prob gap is ≤ 1.0
  (Amendment 2's near-tie bound); otherwise it is a suspected sampler bug.
- **Planned decisive check (numerics-free):** feed known target and draft distributions directly to vLLM's
  rejection sampler and compare millions of draws with the target distribution. This removes model
  numerics entirely and is the strongest evidence of correct speculative sampling.
- **Outcome of the follow-up (2026-11-29 03:00), amended rule.**
  (a) **Qwen3-4B float32: valid, both arms pass.** A0b passes (0/24 prompts rejected, global permutation
  p 0.93, largest TV 0.038). A1 n-gram k8: 0/24, global p 0.40, largest TV 0.039. A5 DFlash k15: 0/24,
  global p 0.76, largest TV 0.049. The original per-position rule also passes A1 and A5 (0 rejections) but
  rejects the A0b control twice, as the audit predicted for that rule.
  (b) **Qwen3-8B bf16, prefix caching off: invalid by its own rule.** A0b fails on one prompt
  (en chat:dolly_mt:146, TV 0.025; global permutation p 0.0005), so plain bf16 decoding of 8B is not
  reproducible between launches even without prefix caching, and the arm results are not interpretable
  under the rule. Descriptively, the arms reject 2 (A3 EAGLE-3), 4 (A4 pruned EAGLE-3) and 3 (A5 DFlash)
  of 24 prompts, with largest TV 0.10, 0.16 and 0.16, almost all on two prompts: chat:dolly_mt:146 (in
  several languages; the prompt where the control also drifted) and ml summarisation:belebele:0b4f5cf76c35.
  The pre-fixed near-tie interpretation applies only to a valid run, so it is not used to rescue (b); the
  top-2 gaps at those two prompts will be measured and reported descriptively, and P0 (D-031) is the
  numerics-free check. Raw data: `results/raw/sampling_qwen3-4b_fp32/`, `results/raw/sampling_qwen3-8b_nocache/`.

### D-030 (2026-11-29) Corrections from an independent audit
- **Context:** an independent audit agent re-traced ~90 published numbers (all matched except one rounding
  slip), re-ran the confirmatory analysis from the raw logs (verdicts and all 204 rows reproduced), and
  reviewed methods and docs. Report kept outside the repo; findings acted on here.
- **H3/H4 scope (code fix, verdict change):** PREREG §3 pre-registers H3 and H4 for A1/A5 on Qwen3-4B only.
  `confirm.py` also counted the A5 pair on Qwen3-8B, which turned the combined H4 verdict into
  "inconclusive". The code now computes and reports out-of-scope pairs (`prereg_scope: false`) without
  counting them. Combined H4 = **confirmed** (as on 4B alone); H3 unchanged (inconclusive). Test:
  `tests/test_confirm_scope.py`. README, final report, C67 updated; the earlier published wording is
  disclosed as corrected.
- **Time zone of exclusions:** telemetry timestamps are IST wall time. Without `--telemetry-utc-offset`, the
  VRAM exclusions depended on the analysing machine's time zone (in UTC the 7 exclusions vanish and, e.g., the
  English head's Malayalam speed-up reads 1.00 instead of 0.97). The committed numbers were computed in IST
  and are correct for this data. `reproduce.sh` and `finish_8b.sh` now pass `--telemetry-utc-offset 5.5`.
- **Reproduction:** `reproduce.sh` now also regenerates the combined 4B+8B tables and the exploratory
  tables; `make analyze` called a missing module and now runs `reproduce.sh`.
- **Wording:** G2's re-weighting test is reported as not informative (no overlap between class mixes); the
  DFlash configuration check is no longer compared with the authors' speed-up as if it were τ; cross-model
  claims are limited to the three reliable models; thinking-mode effects are flagged as confounded with
  sampling and answer length; CIs are described as covering prompt variation only; small effects near 1.0 are
  read as "no gain"; crossover definition states the Bonferroni bound; "lossless" is qualified by near-ties.
- **Not changed (noted for later):** H3/G2 cluster bootstrap resamples requests rather than prompts (CIs too
  narrow by about √3; verdict margins are large except 8B G2(a), which is borderline); coverage CIs bootstrap a
  different statistic from the point estimate; tests for convergence/thinking/xengine code.

### D-031 (2026-11-29) Step 3 approved: fix programme P0–P3, and the P1 offline replay rule (before its data)
- **Approved by the owner (2026-11-29):** the plan in `docs/research/fix-plan.md`, order P0 (numerics-free
  rejection-sampler check) → P1 (lookup drafters) → P2 go/no-go (Indic-vocabulary in-family drafter) → P3
  (EAGLE-3 script-start-token patch). All exploratory; each later step gets its own dated rule before data.
- **P1 offline replay (CPU, existing logs):** under greedy decoding the tokens a lookup drafter would get
  accepted at a step equal the longest prefix match between its draft and the logged continuation, so any
  lookup rule can be scored exactly on `confirm_vllm_4b` A1 requests at concurrency 1, repeat 0 (600 requests,
  their own logged output ids; bf16 near-ties aside).
  - **Calibration (validity):** a replica of vLLM 0.34's n-gram rule (longest suffix match of 2–5 tokens,
    rightmost earlier occurrence, draft the next k=8 tokens, too-short drafts padded with the last token) must
    reproduce the measured per-request τ within 5% in every language; otherwise the replay is invalid.
  - **Variants (fixed now):** V0 replica (min 2, max 5, k 8); V1 longer windows (max 8, 16, 32; k 8); V2
    word-keyed (key = tokens from the start of the last 1 or 2 words, word starts = tokens whose text begins
    with a space; falls back to V0 when no match; k 8); V3 longest suffix match up to 64 tokens (k 8); and the
    same V1–V3 at k 16 as information only.
  - **Go rule (to build an engine plug-in):** a k-8 variant goes forward if its replay τ on Dravidian prompts
    (mean of per-request τ over ta/te/kn/ml) is ≥ 1.10 × V0's, with the paired bootstrap 95% CI of the ratio
    above 1.0, and its English τ is not more than 2% below V0's. The engine run (speed at 1/8/32 users) then
    decides, with the pass rule in fix-plan P1. vLLM's built-in `suffix` method is also run in the engine as a
    free comparison.
- **P1 offline outcome (2026-11-29 01:00):** replay valid (vLLM-rule replica reproduces measured A1 τ within
  0.1–1.1% in every language; 600 requests). **No k-8 variant meets the go rule**: longer match windows give at
  most +5.2% Dravidian τ (2–32 / suffix ≤ 64: ×1.052 [1.046, 1.059]); word-keyed matching gives +4.1% (two
  words) and −3.2% (one word). So the word-keyed drafter is **not built**. The binding limit is the draft
  length: at k = 16 Dravidian τ rises 33–35% (e.g. 2–32 window ×1.353 [1.324, 1.380]) while English rises
  2.8%. Dravidian copy runs are longer than 8 tokens. Tuning (D-020) only tried k ∈ {2, 4, 8}.
  Table: `results/tables/replay_lookup_confirm_vllm_4b{.csv,_go.json}`.
- **P1 engine run (rule fixed before data):** Qwen3-4B, vLLM, report split items as confirm_vllm_4b (first
  50 per language), arms A0, A1 k8 (current), n-gram k16 and k24 (window 2–5 and 2–16), and vLLM's built-in
  `suffix` method (adaptive length, default settings), concurrency 1, 8, 32, 1 repeat. A setting passes if
  its Dravidian speed-up at 1 user (mean over ta/te/kn/ml of the paired speed-up) is ≥ 1.10 × A1 k8's with
  the paired bootstrap CI of the ratio above 1, it is not slower than A1 k8 at 8 and 32 users (CI of the
  ratio not entirely below 1), and English is not more than 2% below A1 k8. Then repeated on SGLang
  (`--speculative-num-draft-tokens`) and on Qwen3-8B.
- **P0 rule (fixed before data):** `indicspec.harness.sampler_check` calls vLLM 0.34's `rejection_sample`
  directly with known target logits (vocabulary 64, 3 drafts + bonus, 200,000 requests per case), for
  deterministic proposals (n-gram/suffix path) and cached draft logits (EAGLE-3/DFlash path), at temperature
  1.0 and 0.7. Tests: first emitted token vs p0 and second token given an accepted first draft vs p1
  (chi-square goodness of fit), plus the first-draft acceptance rate vs its exact value. Pass: no test
  rejected after Holm (α = 0.05 over 8 tests), every TV < 0.01, acceptance rates within 0.005. Top-k/top-p
  masking happens before this function and is not covered.
- **P2 stage 0 (go/no-go, fixed before data):** `scripts/p2_stage0.py`. Qwen3-4B's logged greedy answers
  (confirm_vllm_4b A0, one user, repeat 0; first 20 items per language for en/ta/te/kn/ml; first 30 words of
  each answer). At each word, the drafter (Qwen3-0.6B as same-tokenizer control; Sarvam-1 and Gemma 4 E4B as
  Indic-tokenizer drafters) sees prompt + answer so far as text and greedily writes 12 of its own tokens.
  a1 = its first word equals Qwen's next word; a2 = first two words equal. **Go** if a1 ≥ 0.25 on Dravidian
  words for Sarvam-1 or Gemma 4; otherwise P2 stops after stage 0.
- **P1 engine outcome (2026-11-29 04:09): no setting passes; the rule is not met at load.** Table:
  `results/tables/p1_engine_explore_p1_lookup_vllm_4b{.csv,_go.json}` (`python -m
  indicspec.analysis.p1_engine`). Dravidian speed-up ratio to A1 k8 (95% CI), 1 / 8 / 32 users:
  n-gram k16 window 2–5 ×1.25 [1.21, 1.29] / ×1.12 [1.08, 1.16] / ×0.64 [0.62, 0.66], English 3.9% below
  k8 at 1 user; k16 window 2–16 ×1.21 [1.18, 1.24] / ×1.10 [1.06, 1.14] / ×0.68 [0.65, 0.70]; k24 ×1.26 [1.23, 1.30] / ×0.94
  [0.90, 0.97] / ×0.61 [0.59, 0.63]; vLLM `suffix` (A6) ×1.26 [1.24, 1.29] / ×1.07 [1.04, 1.11] / ×0.69
  [0.66, 0.71], English ×1.07 at 1 user. Every candidate gains 21–26% on Dravidian at one user, as the
  replay predicted, and loses 31–39% at 32 users, where the extra draft tokens cost more verification work
  than they save. So no setting replaces k8 everywhere; the SGLang and 8B repeats are not run. The result
  supports load-dependent draft length (fix-plan P6), not a new drafter.
- **P0 outcome (2026-11-29 04:10): fails by its own rule, on the TV threshold only.** All 8 chi-square tests
  pass after Holm (smallest p 0.33) and all four acceptance rates match their exact values within 0.0006.
  One TV exceeds 0.01: the second token given an accepted first draft, deterministic-proposal path,
  temperature 1.0 (TV 0.0172, chi-square p 0.42). That test has only 15,797 draws, because a one-hot draft is
  accepted 7.9% of the time. A simulation from the exact target with the same sample size gives a null TV of
  0.015 on average (95th percentile 0.019; 15% of correct samplers exceed 0.0172), so the 0.01 threshold
  could not be met by a correct sampler at that size. The threshold was set without checking its null
  distribution; that is an error in the rule, recorded here, and the rule is not changed for this run.
- **P0 follow-up design (2026-11-29 04:25, before its data):** the same code, cases, tests and pass rule, with
  2,000,000 requests per case (in chunks of 500,000; fresh seeds per chunk) so every conditional test has at
  least ~150,000 draws, where the simulated null TV at the 95th percentile is below 0.007. Pass rule
  unchanged: no Holm rejection over 8 tests, every TV < 0.01, acceptance within 0.005.
- **P0 follow-up outcome (2026-11-29 05:16): pass.** All 8 tests pass after Holm (smallest p 0.18), every TV
  ≤ 0.0036 (second-token tests have 159,188–1,021,327 draws), and observed acceptance rates equal the exact
  ones within 0.0003. vLLM 0.34's rejection sampler reproduces the target distribution for both the
  deterministic-proposal path (n-gram, suffix) and the draft-logits path (EAGLE-3, DFlash), at temperature 1.0
  and 0.7. Top-k/top-p masking is applied before this function and is not covered. Raw:
  `results/raw/sampler_check_2m/summary.json` (the failed 200,000-request run stays in
  `results/raw/sampler_check/`).
- **P2 stage 0 outcome (2026-11-29 05:13): no-go.** Next-word agreement a1 with Qwen3-4B (1,870 Dravidian and
  594 English words per drafter, 20 items per language; a2 in brackets): Qwen3-0.6B en 0.41 (0.29), Dravidian 0.10; Sarvam-1 en 0.015,
  Dravidian 0.023; Gemma 4 E4B en 0.44 (0.31), ta 0.33, te 0.17, kn 0.18, ml 0.22, Dravidian 0.228. The go
  bar (Dravidian a1 ≥ 0.25 for Sarvam-1 or Gemma 4) is not met, so P2 stops at stage 0 and stages 1–2 are not
  built. Sarvam-1's near-zero agreement is not a harness fault: it is a base model, and on the chat-formatted
  context it writes its own `[/INST]` marker and restarts the answer in different words (checked on two
  items; adding a BOS token does not change this). Gemma 4 agrees with Qwen about twice as often as the
  same-tokenizer Qwen3-0.6B on Dravidian words, so tokenizer-aware drafting is not ruled out, but an
  off-the-shelf drafter does not meet the bar; it would need distillation onto Qwen's outputs, which is
  outside this plan. Raw: `results/raw/p2_stage0/summary.json`.

### D-032 (2026-11-29) Owner directive: build a fix that speeds up Dravidian speculative decoding, test it across engines and models; finish the release items

- **Directive (owner, 2026-11-29):** "do everything" (profiling and cost model, cards, final report, clean-clone
  check) "but actually make a fix that makes Dravidian spec decoding faster and test it out in all inference
  engines and models". This overrides the brief's non-goal on load-aware policies (§1.4) by the owner's
  explicit instruction; the fix uses vLLM's existing adaptive verification rather than a new controller.
- **Evidence behind the design (before any fix data):** (1) vLLM 0.34's n-gram drafter fills every slot when it
  has no match and verifies them all (source: `ngram/speculator.py`, finalize kernel); on tuning-split replay
  85% of English, 65% of Hindi and 49% of Dravidian n-gram steps have no match (window 2–16), so most verified
  drafts are filler. (2) P1 (C74): longer drafts gain 21–26% on Dravidian at one user but lose 31–39% at 32.
  (3) Conditional acceptance differs by script at equal match length (tuning-split replay, k=24): after a
  2-token match the first draft is accepted 50% of the time in English but 32% in Dravidian text (a 2-token
  match is a character fragment there), while later positions are accepted ~93% (Dravidian) vs ~74%
  (English). A script-agnostic confidence table is miscalibrated for both. (4) vLLM 0.34 has adaptive
  verification: a drafter that reports per-slot confidences has only the globally best slots verified,
  sized by the engine's profiled cost curves; its built-in `suffix` drafter learns pooled, script-agnostic
  confidences online. On this GPU it needs the Triton attention backend (FlashAttention allows no varlen
  decode graphs on sm_120); an engineering spike on 8 tuning items (`results/raw/spike_adaptive_vllm_4b`,
  not a result) confirmed it runs.
- **Fix F1, script-aware copy drafter** (`method: script_ngram`, a vLLM plug-in via
  `register_speculative_method`; no engine patch): vLLM's GPU n-gram lookup (window 2–16, up to k = 24
  drafts), plus a per-slot conditional acceptance confidence looked up from a table indexed by the script of
  the recent context (Latin/other, Devanagari, Dravidian: majority over the script flags of the last 8 tokens),
  the match-length bucket (≤2, 3, 4–5, 6–8, >8 tokens) and the slot position; filler slots get 0, so the engine
  never verifies them. The table is calibrated **only on tuning-split logs** of the same model (greedy replay,
  smoothed towards the script-pooled rate), never on report items.
- **Arms (Qwen3-4B, vLLM, the P1 items: first 50 report items per language, concurrency 1/8/32, greedy, 1
  repeat):** A0 and A1 k8 on the default FlashAttention backend (today's best configuration); A0 and A1 k8 on
  Triton (backend control); F0 (arm A7) = built-in `suffix` k24 + adaptive verification (Triton); F1 (arm A8, Triton); F1-pooled
  = F1 with one script-agnostic table (ablation for the script dimension).
- **Pass rule (fixed before data), identical in form to P1:** F1 passes if its Dravidian speed-up (mean over
  ta/te/kn/ml) relative to A1 k8 **on FlashAttention** is ≥ 1.10 at one user with the paired bootstrap 95% CI
  of the ratio above 1, the CI of the ratio is not entirely below 1 at 8 and at 32 users, and English at one
  user is not more than 2% below A1 k8. The script dimension is credited only if F1 beats F1-pooled on
  Dravidian (CI above 1) at one or more concurrencies without a CI-backed loss at the others. F0 is reported
  against the same rule as the built-in alternative. Greedy outputs of F1 are checked against A0-Triton with
  the Amendment 2 near-tie rule.
- **Replication plan (only if F1 passes on Qwen3-4B):** the same arms and rule on Qwen3-8B (vLLM, table from
  `tune_vllm_8b`), Gemma 4 E4B (vLLM, table from a tuning-split A1 run of that model), and SGLang 0.5.23 for
  Qwen3-4B through its algorithm hook if it supports variable per-request verification; otherwise SGLang is
  reported as not supported, with the reason.
- **Outcome on Qwen3-4B (2026-11-29 14:50)** (`python -m indicspec.analysis.p1_engine --run explore_f1_vllm_4b
  --pair A8.triton:A8.pooled-triton --pair A8.triton:A1.k8-triton`). Dravidian speed-up ratio to A1 k8 on
  FlashAttention (95% CI), 1 / 8 / 32 users, and English at 1 user:
  F1 (A8): ×1.33 [1.27, 1.39] / ×1.67 [1.60, 1.74] / ×1.13 [1.05, 1.20], English ×0.94 (×1.59 at 8, ×1.47 at
  32). **F1 fails the pre-registered rule on the English clause only** (6% below k8 at one user, limit 2%).
  F0, built-in suffix + adaptive verification (A7): ×1.37 [1.33, 1.41] / ×2.23 [2.13, 2.35] / ×1.14 [1.06,
  1.21], English ×1.10 (×1.47 at 8, ×2.73 at 32). **F0 passes every clause.** Script ablation: F1 vs F1-pooled
  ×1.00 [0.97, 1.04] / ×1.12 [1.08, 1.15] / ×0.99 [0.97, 1.02], so the script dimension is credited (gain at 8
  users, no CI-backed loss elsewhere), but F1 as a whole is weaker than F0. Backend control: A1 k8 on Triton vs
  FlashAttention ×1.07 / ×1.27 / ×1.03 (Dravidian), English ×0.99 at one user, so part of every Triton arm's
  gain at 8 users is the backend. Greedy outputs: F0, F1 and F1-pooled match A0-Triton on 53–60% of prompts,
  the same as A1 k8-Triton (50–56%) and as plain decoding across the two backends (52–57%); divergences are the
  usual bf16 effect (D-021), not attributed to the drafters (logprobs were not logged, so the formal near-tie
  check was not run). Table: `results/tables/p1_engine_explore_f1_vllm_4b{.csv,_go.json}`.
- **Replication plan, revised (2026-11-29 15:00, before its data):** F1 did not pass, so the plan above does not
  trigger as written. Because the built-in F0 passed, the replication tests **F0 and F1** (F1 for the script
  comparison) against A0 and A1 k8 on FlashAttention, with the same rule, on (a) Qwen3-8B, vLLM, the same
  items (F1 table from `tune_vllm_8b`); (b) Gemma 4 E4B, vLLM, the same items re-encoded with its own chat
  template, F1 table from a new tuning-split A1 k8 run of Gemma (`tune_vllm_gemma4`, concurrency 1). SGLang
  0.5.23 verifies a fixed number of draft tokens per request (n-gram tree, `draft_token_num` asserted per
  request), so neither F0 nor F1 can be expressed there; SGLang is reported as not supported.
- **Replication outcome (2026-11-29 17:12).** Dravidian speed-up ratio to A1 k8 on FlashAttention (95% CI),
  1 / 8 / 32 users; English at 1 user. **Qwen3-8B:** F0 (A7) ×1.21 [1.18, 1.25] / ×1.36 [1.32, 1.41] / ×1.45
  [1.39, 1.50], English ×1.00 (×1.30 at 8, ×3.33 at 32): **passes**. F1 (A8) ×1.10 [1.07, 1.13] / ×1.38 / ×1.42,
  English ×0.92: fails (1-user Dravidian 1.098 < 1.10; English). **Gemma 4 E4B:** F0 ×1.13 [1.11, 1.14] / ×1.54
  [1.52, 1.57] / ×2.03 [1.99, 2.08], English ×1.06 (×1.24, ×2.33): **passes**. F1 ×0.97 [0.95, 0.98] / ×1.29 /
  ×1.92, English ×0.92: fails. On Gemma, plain n-gram k8 at 32 users is slower than no speculation (×0.55–0.77
  vs A0); F0 makes it ×1.23–1.48. Gemma's F1 table (`tune_vllm_gemma4`) shows 85% of Dravidian steps without a
  match (Qwen 49%): with ~3 tokens per word, a 2-token window rarely recurs. Greedy outputs match A0 on 60%
  (8B: F0 536/900, F1 536/900 vs A1 k8 495/900) and 64% (Gemma: 573, 578 vs 560) of prompts, at least as often as
  the plain copier. Tables: `results/tables/p1_engine_explore_f1_vllm_{8b,gemma4}{.csv,_go.json}`.
- **Conclusion of D-032.** The fix that passes on all three models is configuration, not new code: vLLM's
  built-in suffix drafter with adaptive verification (Triton attention backend on sm_120). Its gain comes from
  not verifying low-confidence drafts, which removes the copier's loss under load. The project's script-aware
  drafter (F1) also removes the loss under load and its script dimension helps at 8 users on Qwen3-4B (×1.12),
  but it is weaker than the built-in drafter at one user and fails the English clause on every model. SGLang
  cannot express either (fixed draft count per request). These are exploratory results on 50 items per
  language, 1 repeat, greedy decoding.

### D-033 (2026-11-29) fastserve: a general procedure for picking a faster lossless serving setup

- **Context:** the owner asked for a "generalised purpose faster inference system". D-032 showed that the best
  setup is a configuration choice that depends on model, language and load, and that a fixed recommendation
  should not be assumed to transfer. `indicspec.fastserve` therefore measures, on the user's own GPU and
  prompts, plain decoding, n-gram k8, and vLLM's suffix drafter with adaptive verification (default and Triton
  attention backends; a candidate whose server cannot start is recorded as unsupported), then picks the highest
  geometric-mean throughput over the tested concurrencies among candidates never more than 2% slower than plain
  at any concurrency, and prints or launches the vLLM command. All candidates are lossless (target-verified).
- **Validation (fixed before its data):** two models not used anywhere in the study, Qwen2.5-7B-Instruct and
  Navarasa-2.0 (Gemma-7B fine-tuned for Indian languages), 8 tuning-split items per language for
  ta/te/kn/ml/hi/en, concurrency 1, 8, 32, 256 tokens, greedy. Reported descriptively: which candidate wins,
  its throughput ratio to plain and to n-gram k8 at each concurrency, and which candidates were unsupported.
  This checks that the procedure runs on new models and what it picks; it is not a confirmatory test.

### D-034 (2026-11-29) Byte-completion drafter: fill the copier's empty steps (owner-approved plan, steps 1–6)

- **Evidence (offline, before any engine data).** In tuning-split greedy replays of Qwen3-4B, the n-gram copier
  (window 2–16) finds no match on 85% (en), 64% (hi) and 48% (Dravidian) of steps, and half of the Dravidian
  no-match steps end inside an incomplete UTF-8 character (byte-level BPE splits most Indic characters). A
  fallback that drafts the most frequent next token given the last two tokens (backing off to the last one),
  chained up to 8 tokens, raises replayed τ from 2.90 to 3.89 (Dravidian), 2.08 to 2.78 (Hindi) and 1.25 to 1.31
  (English). The successor table built from **plain text only** (pilot-split prompt texts tokenised with the
  target's tokenizer; no model outputs) does as well as one built from model outputs, so the drafter needs only
  the tokenizer and some text in the language. Parameters chosen on the tuning split: chain ≤ 8, order-2 contexts
  seen ≥ 2 times, confidence = empirical transition probability (no threshold; adaptive verification trims).
- **Design (B1, arm A9, `method: bytecomp_suffix`, vLLM plug-in).** vLLM's built-in suffix drafter with adaptive
  verification (the D-032 winner, A7) is unchanged; for every request for which it proposes no draft, the
  plug-in fills the draft slots with the successor chain and reports per-slot confidences (the running product is
  formed by the engine), so the engine verifies them only when worthwhile. The table is built by
  `indicspec.drafters.bytecomp_table` from pilot-split texts, never from report items.
- **Pass rule (fixed before data), on the P1 items (first 50 report items per language), concurrency 1/8/32,
  greedy, 1 repeat, Triton backend for both arms:** B1 passes if its Dravidian speed-up relative to **A7**
  (the current best) is ≥ 1.10 at one user with the paired bootstrap 95% CI above 1, the CI is not entirely
  below 1 at 8 and 32 users, and English at one user is not more than 2% below A7. Hindi is reported.
- **Generality (same rule, reported per model):** Qwen3-4B, Qwen3-8B, Qwen2.5-7B-Instruct (not used before) and
  Gemma 4 E4B as a negative control (SentencePiece vocabulary that rarely splits characters; expected gain much
  smaller). SGLang: B1's table is offered to SGLang's n-gram drafter as an external corpus if its API allows; a
  plug-in otherwise; the result is reported against SGLang's own n-gram baseline with the same rule.
- **SGLang arm, fixed before its data (2026-11-29 18:00):** SGLang 0.5.23's n-gram drafter can draw part of its
  draft tree from an external suffix-automaton corpus (`--speculative-ngram-external-sam-budget`, POST
  `/add_external_corpus`). Arm A1-corpus = SGLang A1 (8 draft tokens) with 4 of the 8 draft nodes reserved for
  the external corpus, which is the same pilot-split plain text the vLLM table is built from (668 texts, never
  report items); because the harness flushes SGLang's cache before every cell (D-023), the corpus is removed and
  re-added after each flush. Compared with SGLang's own A1 under the D-034 rule (Dravidian ratio ≥ 1.10 at one
  user with CI above 1, not slower at 8/32, English within 2%). This is SGLang's mechanism (corpus matching),
  not the vLLM kernel; it tests whether the same plain-text knowledge helps SGLang's drafter.
- **D-033 amendment (2026-11-29 18:10, before any validation data):** the first validation attempt stopped before
  any GPU work (Navarasa-2.0 has no chat template; prompts for such models are now the user turns as plain text
  after BOS). fastserve gains the D-034 candidate `bytecomp-av-triton`, whose successor table it builds from the
  prompt texts and the model's own tokenizer. The validation (Qwen2.5-7B-Instruct, Navarasa-2.0; unchanged
  otherwise) runs after the D-034 SGLang job.
- **Outcome on Qwen3-4B (2026-11-29 18:27): B1 fails.** Ratio to A7 (95% CI), 1 / 8 / 32 users: Dravidian
  ×1.05 [1.02, 1.08] / ×0.76 [0.72, 0.79] / ×1.03 [1.01, 1.05]; English ×1.06 / ×1.11 / ×0.52. A7 itself
  reproduced the D-032 run (×1.30 / ×2.23 / ×1.11 vs n-gram k8, against ×1.37 / ×2.23 / ×1.14). Table:
  `results/tables/p1_engine_explore_b1_vllm_qwen3-4b{.csv,_go.json}` (`--pair A9.triton:A7.triton`).
- **Diagnosis so far (from the logs and offline calibration, not guesses).** (1) Acceptance rose as designed:
  tokens per verification step, B1 vs A7, Dravidian 3.76 vs 3.32 (1 user), 3.40 vs 3.22 (8), 3.10 vs 2.93 (32);
  Hindi and English also up. (2) The loss is in step time and queueing: Dravidian at 8 users 19.5 vs 15.8 ms per
  step and 161 vs 87 ms to first token; English at 32 users 29.2 vs 15.3 ms per step and 461 vs 122 ms. (3) The
  fallback's confidences are honest for Indian scripts but not for English (tuning-split replay, predicted vs
  actual acceptance of fallback slots: Dravidian 0.51 vs 0.51 at character ends and 0.43 vs 0.42 mid-character;
  Hindi 0.44 vs 0.42 and 0.36 vs 0.34; English 0.42 vs 0.08), and contexts seen only twice get p = 1.0 but are
  right 68% of the time. Adaptive verification trusts these numbers, so it verifies English fallback chains that
  almost never pay. (4) Open: why Dravidian loses at 8 users although its confidences are calibrated. The
  calibration population was the n-gram copier's no-match steps; in the engine the fallback fires on the suffix
  drafter's no-draft steps, a different set. An instrumented run measures it directly (below).
- **Queue change (2026-11-29 19:20).** Because B1 failed on Qwen3-4B, its Gemma 4 and Qwen2.5-7B runs and the
  SGLang/fastserve jobs queued behind them are cancelled; the Qwen3-8B run is completed for a second data point.
  **Incident:** stopping the chain script also ended the running Qwen3-8B sweep mid-cell (cell 38 of 72); no
  completed cell was lost (cells are written only when complete) and the sweep was resumed from cell 38, but
  this broke the graceful-stop rule. The orphaned server was stopped with `scripts/stop_sweeps.sh`.
- **Instrumented diagnostic (tuning split, not a result):** the plug-in counts, per draft source (suffix draft,
  fallback, none) and context script, the steps and the draft tokens the engine verified (accepted + rejected)
  and accepted. Arms: chain 0 (= A7 behaviour) and chain 8 (= B1), en/hi/ta/te, 32 items, 1/8/32 users.
  A redesign (B2) is registered with its own pass rule after this diagnosis and before any B2 data.
- **Diagnosis completed (2026-11-29 20:00; instrumented tuning-split run `results/raw/diag_b1_vllm_qwen3-4b`,
  not a result).** (a) In the engine the fallback behaves as offline: accepted tokens per fallback step 0.72
  (Dravidian; offline 0.71), 0.63 (Hindi; 0.48), 0.09 (English; 0.04). The population hypothesis in point (4) is
  refuted. (b) The fallback lowers, not raises, the draft tokens verified per Dravidian step (7.8 vs 8.4 with
  chain 0) while raising those accepted (2.36 vs 2.10). (c) The suffix drafter already proposes a draft on ~85%
  of Dravidian steps, so the fallback only acts on ~15% of them; this bounds B1/B2's gain to a few per cent, not
  the 34% of the copier-based replay. (d) Under load every cell runs in one of two regimes (≈25 ms/step and
  ≈0.3 s to first token, or ≈50 ms and 1.3–1.7 s), in both arms; the slow regime coincides with the GPU's thermal
  slowdown flag (0x20) at 86–88 °C and lower SM clocks. Blocks run in sequence (A7 then A9), so B1's 8-user
  "loss" (3 of 4 Dravidian A9 cells slow, 3 of 4 A7 cells fast) is confounded with thermal state. One repeat per
  cell cannot separate a few-per-cent drafter effect from this.
- **B2 (arm A10), fixed before its data.** B1 with (1) the fallback gated to Devanagari and Dravidian contexts
  (English keeps A7's behaviour), (2) a smoothed table (`bytecomp_table --alpha 2`; offline, slots predicted
  ≥ 0.95 are right 98% of the time, against 68% unsmoothed), (3) confidence scale 1.0 (the engine counts in (a)
  show no in-engine miscalibration for Indian scripts). **Protocol against the thermal confound:** ABBA block
  order (A7, A10, A10, A7), every measured cell starts only when the GPU is at or below 78 °C (start temperature
  and wait time logged per cell), the A and B blocks of each arm are pooled per prompt. **Pass rule unchanged from
  B1:** Dravidian ratio to A7 ≥ 1.10 at one user with the paired bootstrap CI above 1, CI not entirely below 1 at
  8 and 32 users, English at one user not more than 2% below A7. Given (c) the expected 1-user gain is about
  5%, so B2 is expected to fail the 1.10 bar while removing B1's English loss; it is reported either way.
- **B1 on Qwen3-8B (completed 2026-11-29 19:48, after resumption):** ratio to A7, 1 / 8 / 32 users: Dravidian
  ×1.04 [1.02, 1.06] / ×1.01 [0.98, 1.04] / ×1.08 [1.06, 1.09]; English ×1.08 / ×1.10 / ×0.54. Fails the 1.10
  bar; the pattern matches the diagnosis (small Indian-script gain, large English loss at 32 users).
- **B2 outcome on Qwen3-4B (2026-11-29 21:08): fails the rule.** ABBA blocks pooled per prompt, cool-down to
  78 °C (total wait small; start temperatures 69–78 °C). Ratio A10 / A7 (95% CI), 1 / 8 / 32 users: Dravidian
  ×1.065 [1.044, 1.087] / ×0.885 [0.857, 0.912] / ×0.981 [0.948, 1.015]; English ×1.02 / ×0.98 / ×0.97. The
  1-user gain is below the 1.10 bar and the 8-user CI is below 1. The English loss of B1 (×0.52–0.54 at 32 users)
  is gone. The 8-user result is sensitive to single cells: per-cell totals give A7 1,065 and A10 1,037 tokens/s
  on average over the eight Dravidian cells, and one A7 cell (Kannada, second A7 block, 1,548 tokens/s against
  919–1,099 for the other A7 cells) carries most of the per-prompt difference; the rule is applied as written.
  Table: `results/tables/p1_engine_explore_b2_vllm_qwen3-4b{.csv,_go.json}` (`--merge A7.abba1=A7 --merge
  A7.abba2=A7 --merge A10.abba1=A10 --merge A10.abba2=A10 --pair A10:A7`).
- **Conclusion of D-034.** The byte-completion fallback is a real but small gain for Indian scripts on top of
  vLLM's suffix drafter with adaptive verification (+4% to +7% at one user on Qwen3-4B/8B), bounded by the 15% of
  Dravidian steps on which the suffix drafter has no draft; it does not reach the pre-set 10%. Gated to Indian
  scripts it no longer harms English. The recommended fix remains D-032's configuration (A7). B1/B2 replications
  on Gemma 4 and Qwen2.5-7B are not run. The SGLang corpus test and the fastserve validation proceed as planned,
  with B2 as fastserve's byte-completion candidate.
- **SGLang outcome (2026-11-29 21:50): fails the rule.** SGLang n-gram with the plain-text pilot corpus as an
  external corpus vs SGLang n-gram alone (A1), Qwen3-4B, ratio (95% CI) at 1 / 8 / 32 users: Dravidian ×1.034
  [1.015, 1.053] / ×1.060 [1.035, 1.084] / ×1.070 [1.048, 1.096]; English ×1.00 / ×0.88 / ×0.94. A small
  consistent Dravidian gain that grows with load; English loses at 8 users (SGLang's corpus cannot be gated by
  script). Table: `results/tables/p1_engine_explore_b1_sglang_qwen3-4b{.csv,_go.json}` (`--base A1 --pair
  A1.corpus:A1`).
- **D-033 validation outcome (2026-11-29 22:25), descriptive.** fastserve on two models not used in the study, 8
  tuning items per language (all six languages mixed), 1/8/32 users, one repeat, no thermal control. Throughput
  ratio to plain decoding (1 / 8 / 32 users): **Qwen2.5-7B-Instruct** n-gram k8 ×1.70 / ×1.09 / ×0.67; suffix +
  adaptive verification (Triton) ×1.75 / ×1.52 / ×1.28; byte-completion B2 ×1.96 / ×1.62 / ×1.24.
  **Navarasa-2.0** n-gram k8 ×1.58 / ×1.13 / ×0.77; suffix + adaptive ×1.80 / ×1.46 / ×1.15; B2 ×1.95 / ×1.72 /
  ×1.27. Suffix + adaptive verification on the default FlashAttention backend could not start on this GPU (as in
  D-032) and was recorded as unsupported. fastserve chose B2 on both models (never slower than plain, highest
  geometric mean) and rejected n-gram k8 (slower than plain at 32 users). The procedure runs end to end on new
  models, including one without a chat template. The B2-vs-suffix differences here (−3% to +17%) come from a
  small, uncontrolled run and are not evidence against D-034's controlled result. Plans: `results/fastserve/*/plan.json`.

### D-035 (2026-11-30) Owner directive "fill the gap": a trained Indic draft head plus the copier (design and rule fixed before data)
- **Gap (from D-032/D-034 diagnosis).** Every lossless gain on Dravidian so far comes from copying (n-gram,
  suffix, byte-completion); copying is bounded by how much of the answer repeats earlier text. The learned
  drafters we tested were trained on mostly English data (A3/A4 EAGLE-3 τ 1.10–1.25 on Dravidian, C64–C67; DFlash
  1.1–1.6×, C52–C56), and a small same-tokenizer model guesses only 10% of Dravidian next words (C76). No drafter
  has learned to continue Dravidian text. Hypothesis: because a Dravidian word is 6–12 Qwen3 tokens, the target's
  hidden state at the first piece of a word largely determines the remaining pieces, so a head trained on the
  target's own Dravidian outputs should accept many more tokens per step than English-trained heads. Prior work
  (exploratory, batch 1 only, no serving engine): TokenLift (word-completion head, Qwen3-4B Tamil ≈2.2 tokens per
  forward pass) and arXiv 2611.12464 (phrase head; Indic results on low-fertility targets).
- **System.** (1) An EAGLE-3 head for Qwen3-4B trained with vLLM Speculators (own venv, offline hidden states) on
  the target's own greedy answers (thinking off) to prompts from sources disjoint from IndicSpec-Bench; (2) a
  vLLM plug-in "hybrid" that per request and step uses the suffix drafter's draft when it has one and the head's
  draft otherwise, with adaptive verification (Triton backend) so drafting shrinks under load; (3) the head alone
  in SGLang (EAGLE3) as the cross-engine check.
- **Training data (no IndicSpec-Bench text, any split).** IndicGenBench XQuAD-IN train/dev (QA, and passages
  for summarisation), IndicGenBench FLORES-IN dev (translation both directions; FLORES dev, not devtest), Aya
  Dataset (human-written chat), UltraChat-200k (English chat). Same prompt templates as the bench. Any candidate
  whose passage, question, sentence or prompt text occurs in any bench row (exact substring after NFC and
  whitespace normalisation) is dropped; drops are counted. Answers: Qwen3-4B greedy, 1,024-token cap.
- **Heads (matched control).** H-ind: about 75% Indian-language (five languages, Dravidian-weighted) and 25%
  English conversations. H-en: English only (same English sources plus English versions of the same tasks).
  Same conversation count, same hyperparameters, steps, seed and draft-vocabulary size; each head's draft
  vocabulary is built from its own training tokens. Exact sizes are recorded with the run before evaluation.
- **Arms.** A11 = H-ind as EAGLE-3 + adaptive verification; A12 = hybrid (suffix + H-ind) + adaptive
  verification; A13 = H-en as EAGLE-3 + adaptive verification. Reference A7.
- **Evaluation.** Qwen3-4B, vLLM 0.34, first 50 report items per language (as D-032/D-034; exploratory), greedy,
  1, 8 and 32 users, ABBA order with cool-down to 78 °C as in D-034, paired bootstrap over prompts per language.
- **Pass rule (primary, A12 vs A7):** Dravidian ratio ≥ 1.10 at one user with the 95% CI above 1; CI not entirely
  below 1 at 8 and 32 users; English at one user not more than 2% below A7. If the hybrid plug-in cannot be built
  or does not run, the primary comparison is A11 vs A7 under the same rule, and this is stated.
- **Attribution (secondary, descriptive):** A11 vs A13 on Dravidian τ and tokens/s; the gain is attributed to
  Indian-language training only if A11's Dravidian τ exceeds A13's with the paired CI above 1.
- **Equality:** greedy outputs must match plain decoding under the D-020/D-021 rule (bf16 near-ties tolerated).
- **If it passes on 4B:** the same recipe on Qwen3-8B and the SGLang check; otherwise those are not run and the
  failure is diagnosed (τ by language, by position in word, draft-vocabulary coverage).
- **Amendment 1 (2026-11-30, owner: "make a bigger audited training set"; before any head is trained and
  before any evaluation data).** The training set triples: **48,000 conversations per head** (H-ind: Tamil,
  Telugu, Kannada, Malayalam 8,250 each, Hindi 3,000, English 12,000; H-en: 48,000 English). The 28,000 answers
  already generated for the first set are reused (the first set's conversations are kept as a subset). Added
  sources, licence allow-list only (no NC, no gated datasets): AI4Bharat IndicQA (native passages and
  questions, CC-BY-4.0), AI4Bharat IndicAlign Anudesh (crowd-written prompts) and Wiki-Chat (CC-BY-4.0),
  IndicGenBench XorQA-IN (MIT), Aya Collection translated tasks (Apache-2.0; no Dolly-derived subset),
  Wikipedia 20231101 passages for summarisation (CC-BY-SA-3.0). Excluded on licence: IndicSentenceSummarization,
  IndicHeadlineGeneration, IndicParaphrase, Samanantar, XL-Sum (all NC); Kannada-Instruct (gated).
  **Audit rules (fixed now).** Prompt side: (a) bench leakage guard as before (any shared 60-character window
  with any bench row, any split); (b) exact and near duplicates removed (same normalised first 200 characters);
  (c) in-language prompts must have ≥ 50% of their letters in the language's script; (d) length 10–4,000
  characters. Answer side, after generation: (e) empty answers dropped; (f) degenerate answers dropped
  (fewer than 30% distinct token 8-grams over an answer of ≥ 200 tokens); (g) for tasks whose answer should be
  in an Indian language, answers with < 50% of letters in that script are dropped from that language's quota
  (counted; the model's choice to answer in English is recorded, not trained on as Indian-language data).
  Quotas are filled from the remaining pool after drops; shortfalls are reported. Audit counts, per-source
  licences, file SHA-256 and a 10-item sample per language/task go into `data/train/d035/audit.json`, and the
  summary into this log before training. **Training change:** at 48,000 conversations the FP8 hidden states
  would not fit on disk, so the heads are trained with hidden states generated on the fly by a vLLM server
  sharing the GPU (Speculators online mode; nothing stored), same hyperparameters for both heads.
- **Amendment 2 (2026-11-30, record of what was run; owner directives).** *Audit result:* H-ind final counts ta
  7,375, te 7,607, kn 7,319, ml 7,495 (8-11% short of 8,250 after drops), hi 3,000, en 12,000 (44,796
  conversations, 28.7M answer tokens); H-en 48,000 (34.7M answer tokens). Answer drops: degenerate (rule f)
  ~6,200 Dravidian, 165 hi, 330 en; wrong language (rule g) 347, mostly kn. The shortfall was accepted rather than
  generating more. Answer generation crashed once (vLLM engine segfault, 02:18); `d035_gen.sh` now restarts the
  server and resumes (up to 6 attempts); 201 duplicate answers from the restart are removed by the audit.
  *Training:* H-ind trained one epoch (24,689 steps of 2,048 tokens, 3 h 20 min, online hidden states), not two:
  training accuracy was flat from about step 6,000, so it was stopped at the epoch-1 checkpoint (plateau stop).
  Held-out validation (3,081 conversations): first-token accuracy 0.78, two in a row 0.63, three in a row 0.53.
  *Order change (owner):* H-ind is checked before H-en is trained; H-en is not yet trained, so the attribution
  comparison (A11 vs A13) is pending. *First check (tuning split, exploratory, C86):* plain, suffix + AV (A7),
  head alone k3/k5 (A11) and hybrid (A12). *Hybrid bug fixed:* vLLM's captured multi-step decode graph for the
  head ran all K = 24 steps whatever step count was requested (27.7 ms per step vs 16.6 for the head alone);
  `vllm_hybrid.py` now clamps the head's decode step count to `eagle_steps` (17.1 ms per step), arm label
  A12.fix1. Neither the pass rule nor the evaluation design changed.
- **Amendment 3 (2026-11-30, before any report item is run with a D-035 drafter).** *Final hybrid setting*
  (tuning split, `tune_d035_v2_vllm_4b`, C88): `mode: skip, suffix_len: 10, eagle_steps: 5`. Per request and step
  the suffix draft is used when the suffix drafter's match continues for at least 10 tokens, otherwise the head's;
  the head is not run on steps where every request uses the suffix draft. Rejected on the tuning split: forcing
  the head above 4 requests (loses the copier's QA/summary gains under load), and choosing by the suffix
  drafter's online confidences (they only update when the suffix draft is chosen, so they freeze; thresholds 0.3,
  1.0, 1.5, 2.5 all fail). A12 in `configs/arms.yaml` carries this setting; the pre-set test is
  `configs/final_d035_vllm_4b.yaml` (A0, A7 ABBA, A12 ABBA, A11, A13). *H-en:* trained on the same number of
  training tokens as H-ind (first rows of its set), one epoch (`scripts/d035_final_chain.sh`). Neither has run yet
  (owner: do not start training yet).
- **Outcome (2026-11-30, C89).** The pre-set test ran (A0, A7 ABBA, A12 ABBA, A11; A13 not run because the owner
  paused training). **The hybrid fails the D-035 pass rule:** Dravidian hybrid ÷ tuned copier 1.097 at 1 user
  (bar 1.10), and its CI lies entirely below 1 at 8 and 32 users (0.86, 0.80). English passes (1.00 at 1 user).
  The tuning-split gain (1.26) did not hold on report items. The trained head reaches tau 4.15 on Dravidian report
  text (public heads 1.10-1.25) but alone is slower than the tuned copier at 1 and 8 users. **Recommendation
  unchanged:** the tuned copier (A7) remains the recommended setup. Diagnosis for any follow-up: the hybrid's
  extra cost per step under batching outweighs its higher tau; the head does not help on copy-heavy tasks.
  Attribution (A11 vs A13) is not tested. Qwen3-8B and SGLang are not run (the rule ties them to a pass).

### D-036 (2026-11-30) Owner directive: a novel, model- and hardware-agnostic drafter that wins with many users; stage 0 = offline replay (plan fixed before data)
- **Why.** D-035 failed under load: the hybrid's head costs ~3 ms per step and loses to the near-free copier at 8
  and 32 users (C89). The owner's target is multi-user serving. Prior work: cross-tokenizer lossless verification
  (Timor et al., ICML 2025; TokenTiming) is English-only, untrained drafters, batch 1; phrase heads (arXiv
  2611.12464) read one target's hidden states; device-aware control (UniSpec, Nightjar, TurboSpec) exists.
- **Idea.** Draft in *text* with a small low-fertility Indic-capable drafter, re-tokenise with the target's
  tokenizer and verify as usual (lossless for greedy and for deterministic drafts under sampling). One drafter
  token covers ~4 target tokens on Dravidian text (2.5-3 vs 11.7 tokens per word), so drafter cost per accepted
  target token falls with the target's token tax; the drafter sees only text, so it works with any target.
- **Stage 0 (this record): offline replay, no training.** Qwen3-4B greedy answers (256 tokens, thinking off) to
  the first 64 tuning items per language (seeded as the sweeps); report items are not used. Drafters: Qwen3-0.6B
  (same tokenizer, control), Sarvam-1 (base), Gemma 4 E4B, Lumma-0.6B if it runs in vLLM; the n-gram copier;
  an oracle that drafts the next W words exactly (ceiling). Acceptance is counted in target tokens whose bytes
  are fully covered by the drafted bytes that match the answer (optimistic) and minus one token at the frontier
  (conservative). Drafter decode cost is measured on this GPU at 1, 8 and 32 sequences; target step cost from a
  model fitted on the D-035 test cells (A0, A7). Projected speed-up at 1/8/32 users =
  tau x s_plain / (s_verify + s_draft).
- **Go rule (stage 1 = train a multi-target text drafter and build the vLLM plug-in).** Some drafter (or a
  copier + text-drafter combination) projects at least 1.10x the copier's projected speed at 8 users on
  Dravidian text, conservative count, with its replayed tau validated by the copier replay matching the measured
  copier tau within 15%. Otherwise no-go, recorded as such.
- **Outcome, stage 0 (2026-11-30, C90): no-go for off-the-shelf text drafters.** Untrained text drafters reach
  3.5-3.8 Dravidian target tokens per step (copier 5.55) and cost 7-14 ms per drafter token on this GPU, so they
  project below plain decoding at 8 users. The idea's ceiling is large (a correct next word is worth 11.5 target
  tokens per step; one-word oracle 5.76x at 8 users), so the bottleneck is drafter accuracy and cost, not the
  verification scheme. Requirement for a stage 1 to beat the copier by 10% at 8 users (same cost model): a drafter
  costing about 2 ms per step that predicts Qwen3's next Dravidian word with roughly 37% top-1 accuracy (Gemma 4
  E4B: 23%, C76). Stage 1 (training a small multi-target text drafter) is not started; owner decision.
- **Stage 1, first check (2026-11-30, owner: go; plan fixed before training).** Train small text drafters from
  scratch on the D-035 answer set (Qwen3-4B greedy answers to the leakage-guarded prompts; no benchmark text),
  as plain prompt + answer text with Sarvam-1's tokenizer (low fertility). Llama-style decoders, about 60M and
  about 140M parameters, saved in Hugging Face format so vLLM serves them unchanged. Evaluated exactly as stage 0
  (same 384 tuning answers, same replay, same cost model) plus next-word top-1 accuracy on Dravidian answers.
  **Go rule (to build the vLLM plug-in):** projected Dravidian speed at 8 users >= 1.10x the copier's projection
  under the same assumptions (conservative count, best-case verify truncation for both). Reported either way.
- **Stage 1 stopped (2026-11-30, owner).** The small text drafter was stopped at step ~5,400 of 11,238
  (validation loss 2.38 at step 5,000) when the direction changed (D-037); it was not evaluated. Stage 1 has no
  result.

### D-037 (2026-11-30) Owner directive: the token tax is a compute problem; two papers (plan fixed before data)
- **Reasoning** (full text: `docs/RESEARCH_PLAN.md`). From the fitted step cost (C80: 10.2 ms fixed + 0.14 ms
  per token in the batch), speculative decoding saves time only below ~73 tokens per step; a lossless decoder
  must process every output token through the full model, so compute per character has a floor of
  (tokens per character) × (compute per token). Speculation refunds the token tax's latency at low load but
  not its compute under multi-user load. The lever at every load is fewer tokens per word.
- **Paper 1 (analysis):** the decomposition, the lossless floor, predicted vs measured crossovers, all D-0xx
  drafters as tests of the bound. No new GPU data except one validation run.
- **Paper 2 (method), kill test, fixed now:** extend Qwen3-4B's vocabulary with Indian-language word/syllable
  tokens chosen by tokens saved on the D-035 answers (hi, ta, te, kn, ml); initialise new rows as the mean of
  their constituent embeddings; train only new rows + LoRA adapters by self-distillation on the D-035 answers
  (answer tokens only), at most ~3 GPU-hours. Evaluate on the D-036 tuning items (64 per language), greedy,
  thinking off, against the original Qwen3-4B answers already generated (`results/raw/replay_d036/answers.jsonl`).
  **Pass (all three):** (1) Dravidian tokens per word on the swapped model's own answers at most 0.4× the
  original's; (2) quality non-inferior: translation chrF against references and QA gold-answer presence each
  within 2 points of the original model's; (3) English chrF/QA within 2 points (no English regression).
  **Reported, not gating:** word-level similarity to the original answers (exact agreement is not used as the
  gate: even lossless drafters reproduce only ~55% of greedy answers exactly because of bf16 near-ties, C89).
  If it passes: vLLM serving at 1/8/32 users (plain and with the tuned copier). If not: stop and report.
- **Outcome, kill test (2026-11-30, C92): fail.** The token cut works (Dravidian 0.39x the tokens per word,
  within the 0.40 bar), but quality does not hold: Indian-language QA drops 6-17 points and chrF 3-13 points, and
  English chrF drops 8 points (answers shorter and paraphrased; English QA unchanged). The swapped model loops about
  twice as often in Indian languages. Under the rule fixed in D-037 the method stops here. Not tested: whether a
  full epoch or more adapter capacity closes the gap (training covered about a third of an epoch in 150 min);
  any further attempt would be a new decision with its own rule, made before its data.
- **Probe (2026-12-01, C93): more training with this recipe does not help.** Held-out loss on Indian-language
  text is 2.4x the original's and got worse with 30 more minutes (0.299 -> 0.321 nats/char) while the training
  loss looked fine; English also drifted (0.046 -> 0.049 -> 0.051). The new words were seen in training, so data
  coverage is not the cause. Likely causes: the recipe (hard-label next-token loss on the model's own outputs,
  constant learning rate, no guard against drift) and undersized new embeddings. A longer run of the same recipe
  is not justified. Any redesign (norm-matched init, KL to the original model, decaying rate, held-out loss
  tracked during training) is a new decision with its own rule.
- **Amendment 1, recipe v2 pilot (2026-12-01, owner: option A; rule fixed before its data).** Recipe v2: the
  original Qwen3-4B weights are frozen (no adapters), so English text cannot drift; new words get separate input
  and output rows (untied, original rows stay tied); input rows start as the mean of their pieces rescaled to the
  original rows' median norm; output rows start as a copy of the word's first piece; one decaying learning rate
  (cosine); the D-037 probe's held-out per-character loss is measured at step 0 and every 100 updates on a fixed
  subset (80 Indian-language, 20 English answers). Variant v2b (only if v2a stalls): v2a plus rank-16 adapters at
  a 10x lower rate. **Go rule for a long run:** within a 40-minute pilot the held-out Indian-language loss falls at
  successive checks and ends at least 25% below the first recipe's 0.299 nats/char (<= 0.224), with English within
  2% of the original (<= 0.047). Otherwise the method stops and Paper 1 is written.
- **Outcome, recipe v2 pilots (2026-12-01, C94): no-go; the tokenizer-swap method stops.** Freezing the model
  protects English (it even improves, 0.046 -> 0.036), but the held-out Indian-language loss falls too slowly:
  0.594 nats/char after 40 minutes with adapters (bar 0.224; original model 0.126), and 1.17 without adapters.
  Across all three recipes the swapped model stays 2.4-4.7x worse per character than the original on held-out
  Indian-language text. Conclusion recorded for Paper 1: cheaply retrofitting a low-fertility vocabulary onto a
  trained high-fertility model does not preserve quality within single-GPU budgets; fixing the token tax needs
  tokenizer-aware (pre)training. Next: Paper 1 (owner-approved plan, D-037).

### D-038 (2026-12-01) Controlled rerun of the tokenizer-vs-speculation comparison (audit of C95; design fixed before data)
- **Why.** An audit found C95 used one of two ABBA repeats (pooled, the Dravidian range at 32 users is about
  1.3-3.2x, not 2.3-3.2x), compared answers of different length (Qwen Telugu hit the 256-token cap 92% of the
  time, Gemma 12%), mixed two runs with different thermal control, and reused report items.
- **Design.** Qwen3-4B vs Gemma 4 E4B, each plain (A0) and with the tuned copier (A7), 1/8/32 users, in one session
  in model order Qwen, Gemma, Gemma, Qwen (two repeats per model), cool-down to 78 C, answers up to 1,024 tokens;
  QA and translation only (bounded answers); 29 report items per language at pool positions 167-195 of the
  qa+translation pool, none used by any earlier run.
- **Reported (no pass rule; exploratory):** per-user words/s pooled over repeats (geometric mean per prompt);
  Gemma plain / Qwen best and Gemma best / Qwen best per language and load with bootstrap CIs over prompts and
  the per-repeat values; share of answers ending before the cap; QA gold presence and translation chrF per model.
  The comparison is labelled "Gemma 4 E4B vs Qwen3-4B" (model and tokenizer differ together), not a pure
  tokenizer effect.
- **Audit corrections (2026-12-01, before showing the work).** (1) C95 superseded by C97 (pooled repeats:
  Dravidian 1.79-3.16x at 32 users, not 2.3-3.2x; labelled Gemma 4 E4B vs Qwen3-4B, not a pure tokenizer
  effect); controlled rerun D-038. (2) C98: per-language heat drift up to 1.9x at 32 users; D-035's 8/32-user
  ratios are heat-sensitive, its 1-user verdict is robust. (3) Cost-model wording: a/b is a fitted scale, not
  a measured crossover; break-even is tau > (a + b c (1+k)) / (a + b c); laptop-specific; the compute floor
  binds only when compute-bound (RESEARCH_PLAN section 2 rewritten; costmodel.py docstring corrected).
  (4) The first 50 report items per language were reused across D-032, D-034, D-035 and C95: they are report
  items reused for exploratory tests, not held-out. (5) D-037's conclusion is narrowed to: our three short
  recipes (at most 3 GPU-hours, hard-label self-distillation, 18 QA items per language) did not hold quality;
  it does not show that retrofits cannot work. (6) D-035 at 1 user is 1.097x (bar 1.10), written as such.

### D-039 (2026-12-01) Drafter governor: choose the drafter per step from measured speed (rule fixed before data)
- **Why.** The D-035 hybrid lost to the copier under load (C89). Per-step cost beyond plain verification
  (final_d035 cells): head alone 3.9 / 3.5 / ~0 ms at 1 / 8 / 32 users, hybrid 3.7 / 8.3 / 10.6 ms, so the
  hybrid's cost under load is not the head's forward pass alone (extra verification of rejected drafts, two
  drafters per step) and a fixed cost model mispredicts it.
- **Design.** `src/indicspec/drafters/governor.py` (pure Python, CI-tested) and mode `govern` in
  `vllm_hybrid.py` (arm A14): as A12 (copier when its match runs >= 10 tokens, head otherwise, head skipped
  on all-copy steps), but on steps where some request would use the head, an epsilon-greedy bandit per
  batch-size bucket (1, 2-3, 4-7, 8-15, 16-31, 32-63, 64+) picks head on/off from the measured tokens per ms
  of earlier steps (20 samples per mode per bucket first, then 5% exploration).
- **Test (tuning split only):** `configs/govern_d039_vllm_4b.yaml`, A7 and A14 in ABBA order, A12 once, 1/8/32
  users, cool-down to 78 C. **Pass (to move to a report-item test):** Dravidian A14 / A7 at least 1.05 at 1 user
  and at least 0.97 at 8 and 32 users (point estimates, per-repeat values reported), and A14 at least A12 at
  8 and 32 users. Runs after D-038 finishes.
- **Outcome (2026-12-01, C99, C100).** The controlled rerun confirms the direction and gives defensible
  numbers: at 32 users Gemma 4 E4B without a drafter is 1.9-2.6x faster per user on Dravidian text than
  Qwen3-4B with the tuned copier; with the copier on both, Gemma leads at every load (1.15-1.75x at 1 user,
  2.4-3.8x at 32). At 1 user Qwen + copier beats Gemma plain (0.60-0.85x). Repeats agree within 1-14%
  (heat controlled). Gemma's Indian-language translations score higher (chrF 58-63 vs 25-32), QA is similar,
  and none of its answers hit the 1,024-token cap (Qwen 9-21% on Dravidian). Supersedes C97 for the README.
- **Outcome (2026-12-01, C101): fail.** The governor keeps the hybrid's gain at one user (1.07x the copier) and
  beats the hybrid at 32 users (1.08x), but stays below the copier at 8 and 32 users (0.88x, 0.80x). Hypothesis:
  a standing cost of carrying an EAGLE-3 head in the engine (extracting the target's auxiliary hidden states every
  step, the plug-in's bookkeeping) that no per-step choice can remove. Diagnostic before any further governor
  work: the same plug-in with the head forced off on every step (`gov_force: off`), against the copier, at 8 and
  32 users. If it is still clearly below the copier, the overhead is structural and the fix belongs in request
  routing (IndicRoute), not in-engine drafter selection.
- **Diagnostic outcome (2026-12-01, C102): the overhead is structural.** With the head never drafting, the
  plug-in is still slower than the plain copier at 32 users (0.47-0.89x) at the same acceptance, so per-step
  drafter selection inside one engine cannot beat the copier under load. Consequences: (1) mixing a learned head
  and a copier pays off only at low load; (2) the load-aware choice belongs in request routing (send low-load
  traffic to a head-equipped server, high-load traffic to a copier-only server: IndicRoute); (3) an engine-level
  fix would need vLLM to skip the head's per-step work (auxiliary hidden states, draft KV, bookkeeping) when the
  head is idle; noted as a possible upstream item, not started.

## D-040: capacity curves and IndicRoute (2026-12-01)
- **What.** IndicRoute, the load- and language-aware router that D-038 and D-039 point to: an OpenAI-compatible
  proxy that detects each request's script and sends it to the backend that is fastest for that language at the
  current load, plus a capacity calculator (users per GPU at a per-user speed target, for a given language mix).
- **Data it needs (exploratory, set before data).** Capacity curves for Qwen3-4B and Gemma 4 E4B, plain (A0) and
  tuned copier (A7), at 1/2/4/8/16/32/48 users on en/hi/te; configs `capacity_d040_*`, chain
  `scripts/d040_chain.sh`. Each cell sends max(16, 2 x users) prompts (capped at 96; new sweep option
  `prompts_per_user`) so every user stays busy. Report items at pool positions 196-291 (unused by earlier runs).
- **Caveat found while designing this.** D-038 sent 29 prompts per cell, so its "32 users" cells peaked at 29
  requests in flight and then drained; C99's 32-user figures are for that load. Noted in C99; the capacity curves
  measure the load directly.
- **Measures.** Per-user words/s (median over requests), total words/s per GPU, per language, model, arm and load.
  The calculator interpolates these; the router's rule is read off the same table (no new tuning on report data).
- **Fix before the 48-user cells (2026-12-01 05:55).** The sweep launched every server with vLLM's batch cap
  of 32 running requests (`max_num_seqs`, not configurable until now), which would queue 16 of 48 users.
  Stopped gracefully after 6 cells (all at <= 16 users, where the cap does not bind), added `max_num_seqs`
  to the sweep (64 for D-040) and resumed. Earlier runs never exceeded 32 users, so they are unaffected.
- **Outcome (2026-12-01, C103-C105).** Capacity: at 48 users Gemma 4 E4B gives 3.0x (te), 2.6x (hi) and 1.3x (en)
  the GPU words/s of Qwen3-4B + copier; Qwen3 + copier stays fastest per user only for English at <= 8 users.
  Calculator (1,000 users, hi/en/te 50/30/20, p10 >= 15 words/s): 58 GPUs on Qwen3-4B + copier vs 24 on Gemma +
  copier; routing per language adds 0-2% because Gemma wins every language at the loads that bind. So the
  production lever is model (tokenizer) choice, with the calculator as the sizing tool; per-request routing between
  these two models is not worth its complexity. The proxy itself costs 0-5% (live test). Both models cannot share
  this 24 GB GPU, so a two-model live test needs two GPUs (not run).

## D-041: capacity curves pass 2, higher loads, random arrivals (2026-12-01)
- **Why.** Before Paper 1: D-040 is one pass, covers only Telugu of the Dravidian languages, and Gemma 4 meets the
  speed targets at its highest load (48), so its capacity is a bound, not a number. All runs so far are closed-loop.
- **Runs (exploratory, set before data).** (1) `capacity_d041_*`: second pass with the model order reversed (Gemma
  first), all six languages, 1-96 users, max(16, 2 x users) prompts per cell (up to 192, pool positions 196+; the
  first 96 match D-040), engine batch cap 128. (2) `poisson_d041_*`: Poisson arrivals at 0.5 / 1 / 2 requests/s,
  64 requests per cell, en and te, Gemma plain and + copier, Qwen3-4B + copier; measures per-user words/s and
  time to first token under random arrivals. Chain `scripts/d041_chain.sh`.
- **Analysis.** Pass-to-pass agreement on the shared cells (en/hi/te, 1-48 users) is reported; pooled curves feed
  the calculator. A pass difference above 15% in a cell is flagged, not averaged away.

## D-042: same model, two tokenizers (2026-12-01)
- **Why.** Gemma 4 E4B vs Qwen3-4B (C99, C103) changes the model family together with the tokenizer, so a reviewer
  can attribute the capacity gap to Gemma being a more efficient model. Two checks, both exploratory:
  1. **English as control (no GPU).** Both tokenizers need about the same tokens per English word, so the English
     Gemma/Qwen ratio estimates the model-efficiency part; the Indian-language ratio divided by it is compared with
     the tokens-per-word ratio. D-040, plain, 48 users: en 1.37x, hi 3.75x, te 4.57x -> after the English control
     hi 2.7x, te 3.3x, vs Telugu tokens per word 11 vs 3 (~3.8x).
  2. **Same weights, two vocabularies (GPU).** Qwen3-4B vs its D-037 swap (`~/.cache/indicspec/d037/model`,
     175,669-token vocabulary; quality is worse, C92, but per-step cost does not depend on answer quality).
     Identical prompt ids, 512 output tokens with EOS ignored, 1/8/32/64/96 users, en/hi/te, ABBA order
     (`tokswap_d042_*`, after D-041 via `scripts/d042_after.sh`).
- **Measures and prediction (set before data).** GPU tokens/s, swap / original, per load; prediction about 1.0
  (the larger output layer adds ~15% vocabulary, a small share of a 4B model's step). Words/s gain = tokens/s ratio
  / tokens-per-word ratio from C92 (te 0.34, hi 0.50, en 0.96), i.e. about 2.9x (te) and 2.0x (hi) if the prediction
  holds. A tokens/s ratio below 0.9 at any load is reported as a cost of the larger vocabulary.

- **D-041 outcome (2026-12-01, C106-C108).** Passes agree (median per-user ratio 0.99); 10/84 cells differ >15%, mostly
  Qwen3-4B + copier near its fall-off. Gemma 4 E4B saturates by ~48 users; at 96 users it gives 2.4-3.0x Qwen3-4B's best
  GPU words/s on Dravidian, 2.6x Hindi, 1.0x English. Calculator GPU counts are sensitive near a target (ranges in C107);
  the saturated-throughput ratio is the paper's headline. Poisson rates (0.5-2 req/s) were too low to saturate the GPU;
  at those light loads the same ordering holds (Telugu per-user 42 vs 20 words/s at 2 req/s). A saturating Poisson run
  (4-12 req/s) is left for later.
- **Outcome (2026-12-01, C109, C110): the prediction held.** Same weights with a 24k-larger Indian vocabulary run at
  0.987-1.004x the original's tokens/s at 1-96 users, so words/s follow tokens per word: 2.9x (te), 2.0x (hi), 1.04x (en).
  English as control: after removing Gemma's 1.35x model-efficiency edge, its lead on Indian languages is 2.6-3.5x, vs a
  tokens-per-word ratio of 3.5-4.3x; the tokenizer explains most of the Gemma/Qwen capacity gap. The two swap runs have no
  run manifest (the schema rejected a local model path at the end of each block; cells and requests were written first);
  the sweep now records local models as `local:<path>`.

## D-043: saturating Poisson arrivals (2026-12-01)
- **Why.** D-041's Poisson rates (0.5-2 req/s) left the GPU lightly loaded (C108). Telugu answers average ~53 words, so
  Gemma 4 saturates near ~11 req/s and Qwen3-4B + copier near ~4 req/s (C106).
- **Run (exploratory, set before data).** Poisson at 4 / 8 / 12 req/s, 192 requests per cell, en and te, Gemma 4 E4B plain
  and + copier, Qwen3-4B + copier, client and engine cap 128 in flight; `poisson_d043_*`, chain `scripts/d043_chain.sh`.
  Measures: per-user words/s (mean, p10), time to first token (median, p90), GPU words/s. Summarised with
  `scripts/poisson_summary.py`.
- **Outcome (2026-12-01, C113).** Under random arrivals Qwen3-4B + copier saturates on Telugu at ~207 words/s: at 8
  and 12 req/s users get 3-4 words/s and the 90th-percentile first token takes 4.0-7.4 s, while Gemma 4 E4B + copier
  gives 21-29 words/s with first tokens within 0.16-0.22 s and is not yet saturated (437 words/s at 12 req/s). On English
  Qwen3-4B + copier leads at 4 req/s and falls behind Gemma from 8 req/s. Only 125 requests per cell were available.

## D-044: is the tokenizer effect model-independent? (2026-12-01)
- **Why.** C106-C110 rest on one model pair (Gemma 4 E4B vs Qwen3-4B) and one same-weights swap (Qwen3-4B). The claim
  "under load, capacity follows tokens per word" needs more model families.
- **Item 1: same weights, second family.** OpenHathi-7B (Llama-2 architecture, 48,064-token vocabulary, full
  multi-head attention) plus the same 24,000 Indian word tokens as D-037 (mean-of-pieces rows, no training: answers
  are not meaningful, per-token cost is what is measured; vocabulary +50%, a stronger test than Qwen's +16%).
  Identical prompt ids (sweep option `retokenize_with`), 512 output tokens with EOS ignored, en/hi/te, 1/8/32/64
  users, ABBA order. Prediction (set before data): tokens/s ratio swap / original >= 0.9 at every load.
- **Item 2: capacity across families.** Eight models, four families: Qwen3-4B, Qwen3-8B, Qwen2.5-7B, Gemma 4 E4B,
  Gemma-7B (Navarasa 2.0), Llama-2 (OpenHathi-7B, Tamil-LLaMA-7B), Sarvam-1 (2B). Plain decoding, fixed 512-token
  answers, en/hi/ta/te, 1/8/32/64 users, one pass, prompts re-encoded in each model's own format (prompt pool capped
  at 800 Qwen tokens so every model fits a 4,096 context). Words/s = GPU tokens/s / tokens per word of the model's
  tokenizer on the parallel FLORES sentences (`scripts/d044_fertility.py`).
- **Analysis (set before data).** Per language and load, log(words/s) against log(tokens per word) across models,
  with model size and architecture reported alongside (KV-cache size differs: Llama-2 models have no grouped-query
  attention). The claim is supported if, at 32-64 users, the Indian-language words/s ranking across models follows
  tokens per word more closely than parameter count (rank correlation reported), and the same-weights ratio holds.
- **First attempt had no prompts (2026-12-01 18:18).** Capping the prompt pool at 800 Qwen tokens leaves 131 items, so
  `prompt_offset: 196` selected none; Qwen3-4B's 16 cells ran empty (`results/raw/xfam_d044_qwen3-4b`, 0 requests) and
  the chain was stopped before any measurement. Rerun with `prompt_offset: 0` under run names `xfam_d044b_*` and
  `tokswap_d044b_*`; nothing else changed. Tokens per word (results/tables/d044_tokens_per_word.json) and the swap model
  from the first attempt are kept; Tamil-LLaMA is served from its local folder (its snapshot lacks README.md).
- **Incident: laptop crash during the rerun (2026-12-01 18:25).** Windows logged an unexpected shutdown (Kernel-Power
  41) about 5 minutes into `xfam_d044b_qwen3-4b`, after 3 of 16 cells (saved, 0 errors, start temperatures 60-68 C).
  Most likely cause (owner observed high RAM use): WSL may use up to 40 GB + 12 GB swap of the laptop's 64 GB and keeps
  file cache from the earlier OpenHathi swap build (13.5 GB loaded, 14 GB written) and tokenizer loads, then vLLM
  started on top while Windows apps were open. A power or thermal trip cannot be excluded. **All runs paused by the
  owner.** Before resuming: lower the WSL memory cap and enable cache reclaim (`.wslconfig`, owner's OK needed), drop
  Navarasa-7B (fp32 weights, 32 GB) from the model list, and check free memory between models in the chain.
- **Outcome (2026-12-02, C114, C115): supported.** Across 7 models from 4 families, Indian-language words/s rank with
  tokens per word (rho 0.74-0.93) and not with size (negative rho); 53-86% of the cross-model spread in log words/s comes
  from tokens per word. The same-weights test holds in a second family with a 50% larger vocabulary: tokens/s 0.96-1.01x,
  so 2.2x Telugu words/s. Within one model, Tamil-LLaMA serves 4.7x more Tamil than Telugu words at similar tokens/s. The
  pre-set rule (ranking follows tokens per word more than parameter count; swap ratio >= 0.9) is met. Qwen3-4B uses a clean
  rerun; Tamil-LLaMA ran on a retry (its first attempt failed to read its SentencePiece tokenizer; a local copy with a
  converted tokenizer.json and the same weights was used).

## D-045: second pass of the cross-family test, for intervals (2026-12-02)
- **Why.** C114 is one pass (review panel: no intervals, ties among the three Qwen models). Owner approved a second
  pass before deciding on the paper rewrite.
- **Run (exploratory, set before data).** The seven D-044 models with identical settings (`xfam_d044r2_*`), model
  order reversed (Sarvam-1 first, Qwen3-4B last) so heat drift is visible; RAM safeguards as after the D-044 incident.
- **Analysis.** Per (model, language, users): pass-2 / pass-1 GPU tokens/s (flag > 15%); pooled words/s with the
  two-pass range; Spearman rho per pass and on pooled values, plus a bootstrap over models (resample the 7 models
  with replacement, 2,000 draws) for a 95% interval on rho; the variance split per pass. Qwen3-4B pass 1 = the clean
  rerun (xfam_d044c).
- **Outcome (2026-12-02, C116).** Measurements reproduce (median pass ratio 1.01; 3/112 cells > 15%, Qwen3-8B at 64
  users) and the model ranking is identical in both passes, but with 7 models the bootstrap intervals on rho are wide and
  reach zero for Telugu at 32-64 users. Paper wording: capacity ranks with tokens per word in both passes across 7 models;
  the sample of models is too small for a firm statistical claim; the same-weights swaps (C109, C115) carry the causal
  argument. No RAM incidents (watchdogs never tripped).

- **Correction (2026-12-06).** The 220 FLORES-derived items per language used by taxcheck, speccheck and the tokens-per-word measurements are IndicGenBench passages (Belebele groupings of about 4 devtest sentences, median 74 English words), not single sentences, as several notes and claim rows said (fixed in C91, C118, docstrings). Found by an external contributor on vLLM issue #71515, who reproduced our ceilings exactly after grouping their devtest sentences the same way. Ratios such as ceiling / full-vocabulary ceiling do not depend on the text unit; absolute ceilings do.

## D-046: survey of public EAGLE-3 heads on Indian languages (2026-12-07)
- **Why.** C118 and vLLM #71515 covered three heads. The question from the thread: is the missing coverage a few heads
  or most of them?
- **Method (exploratory; no pass rule; recorded after the run, which needed no GPU).**
  - 277 EAGLE-3 repositories found on the Hugging Face Hub; 30 popular or language-specific ones probed.
  - Each head's `d2t` read with HTTP range reads (safetensors header and d2t bytes, or the d2t storage inside a
    `pytorch_model.bin` zip). No head weights downloaded; only target tokenizers.
  - Coverage, oracle-ceiling ratio and token cost computed with vLLM's `draft_coverage` module (our PR
    vllm-project/vllm#72257, commit a254920) on the 220 data/bench FLORES passages per language, k=3.
  - Script: `scripts/d046_head_survey.py`. Output: `results/tables/d046_head_survey.json`.
- **Outcome (C119-C121).**
  - 22 pruned heads (17 distinct vocabularies) and 8 full-vocabulary heads.
  - 11 of the 17 vocabularies are below a 0.5 ratio on all four Dravidian languages.
  - The RedHat Gemma 4 heads are at 0.27-0.28 on every Indian language.
  - Heads trained on a language cover it. Kannada is the language most often left out.
  - Byte-split text reaches a ratio of 1.0 while costing many tokens, so the vLLM tool now also reports token cost.
  - Posted on vLLM #71515 (comment 7495425822). A training-side fix that builds per-language draft vocabularies was
    later opened by another contributor (vllm-project/speculators#1494).
- **Limits.**
  - Oracle ceilings only, not measured acceptance.
  - For heads without a declared verifier, the target was taken from the repository name.
  - The Llama 3.1 tokenizer came from an ungated copy (`unsloth/Llama-3.1-8B-Instruct`, same 128,256-token
    vocabulary).

## D-047: coverage check vs independent L4 measurements; vLLM acceptance counters (2026-12-08)
- **Why.**
  - On vLLM #71515 another contributor (ahlag) measured samstealth's two Qwen3-8B EAGLE-3 heads on one L4 (vLLM 0.34,
    K=3, 1 and 16 clients, 7 languages). Head A has RedHat's `d2t`; head B has per-language shares and declares its
    languages.
  - They asked whether `draft-coverage` flags zh-Hant for B (not declared, but sharing tokens with zh-Hans).
  - Their A ja τ (1.24) was above our oracle ceiling (1.19).
- **Method (exploratory; recorded after the runs; owner approved the GPU runs and the downloads).**
  - Ran `vllm bench draft-coverage` (PR #72257, a254920) for A and B on FLORES-200 devtest (1,012 sentences per
    language; FLORES tarball downloaded to WSL `~/.cache/indicspec/flores200`, not committed).
  - Compared its flags with their throughput. A run counts as flagged if its ratio is < 0.5 or its language is
    undeclared.
  - Ran head A (2 GB download) on Qwen3-8B BF16 here (RTX 5090, vLLM 0.34) with their prompts and settings:
    500 prompts per language (en, zh-Hans, zh-Hant, ja, th), plus ja/zh-Hans with `ignore_eos` (200 each). Kept
    vLLM's counter deltas and the output token ids. Computed the oracle on the same tokens.
  - A minimal repro with public models only (Qwen3-4B with a Qwen3-0.6B `draft_model`).
  - Scripts: `scripts/d047_spec_run.py`, `scripts/d047_analysis.py`, `scripts/d047_repro_counter.py`.
  - Data: `results/raw/d047_l4_validation/`. Table: `results/tables/d047_analysis.json`.
- **Outcome (C122-C124).**
  - zh-Hant on B: ratio 0.69, no low-ratio warning, flagged only as "not a declared language".
  - Against the L4 at 16 clients: all 10 slowdowns flagged, 0 missed, 1 false alarm (A ko, ratio 0.47, 1.10x).
    At 1 client: 8 of 8 flagged, 3 false alarms.
  - The τ above the ceiling comes from vLLM's counters, not the ceiling. `Scheduler.update_from_output` records
    `num_accepted` before the output is cut at a stop (EOS or `max_tokens`), so drafts accepted past the stop are
    counted but never returned.
  - On the returned tokens, the oracle bounds τ in every language.
  - Posted on #71515: comments 7502399639 and 7502679087. The owner chose not to open a separate issue.
- **Limits.** One GPU type per side. Greedy outputs differ across GPUs, so the L4 comparison uses the counter
  pattern, not identical text. 21 runs are too few to tune the 0.5 threshold.
