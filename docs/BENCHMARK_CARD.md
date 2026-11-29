# IndicSpec-Bench: benchmark card

*Deliverable D1 of the brief. All numbers below are read from `data/MANIFEST.json` and `data/bench/*.jsonl`
(built by `python -m indicspec.data.build`, checksummed in the manifest).*

## What it is

A frozen set of prompts for measuring **speed and draft acceptance** of speculative decoding in six languages,
with the same content in every language (parallel items), so that a language difference is not a content
difference.

- **Languages:** Tamil (ta), Telugu (te), Kannada (kn), Malayalam (ml), Hindi (hi), English (en, control).
- **Tasks:** open chat, reading-comprehension QA, summarisation, translation from English, translation into
  English (the last for the five Indian languages only).
- **Format:** one JSON object per row: `item_id`, `task`, `lang`, `split`, `messages` (chat turns),
  `prompt_token_ids` (Qwen3 chat template, thinking off), `licence`, `flores_derived`.

## Size

| Task | Source (pinned revision in the manifest) | Licence | Pilot | Tuning | Report | Languages |
|---|---|---|---|---|---|---|
| chat | CohereLabs/aya_evaluation_suite, Dolly machine-translated | Apache-2.0 (upstream Dolly CC-BY-SA-3.0) | 120 | 240 | 840 | 6 |
| qa | google/IndicGenBench_xquad_in | CC-BY-SA-4.0 | 144 | 288 | 1,008 | 6 |
| summarisation | facebook/belebele passages | CC-BY-SA-4.0 | 162 | 318 | 1,122 | 6 |
| translation (en → xx) | google/IndicGenBench_flores_in (FLORES devtest) | CC-BY-SA-4.0 | 132 | 264 | 924 | 6 |
| translation (xx → en) | google/IndicGenBench_flores_in (FLORES devtest) | CC-BY-SA-4.0 | 110 | 220 | 770 | 5 |

Rows are counted over all languages (for example, 140 chat items × 6 languages = 840 report rows). Nine English
probe prompts (`probes_en.jsonl`) are engineering checks only.

## Splits and how they were used

- **pilot (10%)**: designing the study (pilot runs, D-018/D-019); also the plain text from which the
  byte-completion tables are built (D-034).
- **tuning (20%)**: choosing draft lengths (D-020) and calibrating confidence tables (D-032/D-034).
- **report (capped at 200 items per task)**: the only split the confirmatory analysis reads
  (`analysis/confirm.py` filters `split == "report"`). Exploratory follow-ups (P1, D-032, D-034) use the first
  50 report items per language and are labelled exploratory.
- Items beyond the report cap would be dropped; no task reached the cap, so none were. There is no separate
  held-out split.

Items are ranked by a seeded hash of the item id (`data/build.py: assign_splits`), identically across languages,
so every split is parallel.

## Intended use

Measuring tokens per second, time per output token, draft acceptance and their dependence on language and load,
for speculative-decoding methods in serving engines.

## What it does **not** measure

- **Answer quality.** No result in this project is a quality claim. Machine-translated chat prompts (Aya Dolly)
  can be unnatural; no native-speaker review has been done.
- **Long contexts.** Prompts are kept within a 4,096-token window (minus the answer budget) under the Qwen3
  tokenizer; Indian-language prompts are 3–5× longer in tokens than their English versions.
- **Other scripts and languages** beyond the six listed.

## Known issues

- FLORES-derived items (summarisation, translation) share source sentences with the FLORES benchmark, which may
  be in some models' training data; `flores_derived` marks them.
- Unicode NFC normalisation changed 122 QA rows and 100 summarisation rows at build time (counted in the
  manifest).
- `prompt_token_ids` are Qwen3-specific; other models re-encode `messages` with their own chat template
  (`harness/sweep.py: retokenize`).

## Licence and redistribution

Each row carries its source licence (CC-BY-SA-4.0 or Apache-2.0); the project code is Apache-2.0. The
repository ships the builder and `data/MANIFEST.json`, not the prompt files (D-013): `make data`
(`python -m indicspec.data.build --verify`) downloads the pinned source revisions, rebuilds `data/bench/` and
checks every file against the manifest's SHA-256.
