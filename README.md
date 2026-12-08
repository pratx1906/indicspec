<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="IndicSpec: the word Telugu is 2 tokens in English but తెలుగు is 9 tokens for Qwen3" src="docs/assets/banner-light.svg" width="100%">
</picture>

**Serving Indian languages fast: where speculative decoding breaks, why, and what sets GPU capacity instead**<br>
Tamil · Telugu · Kannada · Malayalam · Hindi · English &nbsp;·&nbsp; Qwen3 · Gemma 4 · vLLM · SGLang &nbsp;·&nbsp; one 24 GB laptop GPU

[![CI](https://github.com/pratx1906/indicspec/actions/workflows/ci.yml/badge.svg)](https://github.com/pratx1906/indicspec/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-writing%20paper%201-eda100)
![vLLM](https://img.shields.io/badge/vLLM-0.34.0-2a78d6)
![SGLang](https://img.shields.io/badge/SGLang-0.5.23-2a78d6)
![GPU](https://img.shields.io/badge/GPU-RTX%205090%20Laptop%20%C2%B7%20sm__120-1baf7a)
[![License](https://img.shields.io/badge/license-Apache--2.0-52514e)](LICENSE)

[TL;DR](#tldr) · [Main results](#main-results) · [Objective](#objective) · [What we built](#what-we-built) · [Fixes](#how-the-fixes-work-architecture-and-execution) · [Findings](#key-findings) · [Reproduce](#reproduce) · [Status](#status) · [Technical summary](docs/TECHNICAL.md) · [Full report](docs/REPORT/final-report.md)

</div>

---

## TL;DR

- **The problem.** Indian languages cost **4–7× more tokens** than English for the same content, so every answer
  needs 4–7× more forward passes: slower for each user and fewer users per GPU.
- **Speculative decoding, the standard fix, breaks.** English-trained drafters give **0.97–1.6×** on Dravidian
  text and become *slower than no drafter* at 8+ users. Cause: 52–81% of the tokens are fragments of one letter,
  which their pruned vocabularies cannot propose.
- **We built the fixes and tested each against a rule fixed in advance.** A tuned copier (**3.4×** for one user,
  the recommended drafter), our own Indian EAGLE-3 head (**4.15 tokens/step** vs 1.1–1.25 for public heads), a
  hybrid (**3.73×**), a load-aware governor, byte completion and a vocabulary swap. Every learned drafter loses to
  the copier once 8+ users share the GPU.
- **Core finding: speculation refunds latency, not compute; the tokenizer sets capacity.** At 96 users one GPU
  serves **2.4–3.0× more Dravidian words/s** with Gemma 4 (Indian-friendly tokenizer) than with Qwen3-4B + its best
  drafter. With the *same Qwen3-4B weights* and 24,000 added Indian word tokens, speed per token is unchanged
  (0.99–1.00×), so Telugu output rises **2.9×** at every load.
- **Not model-specific:** the same holds for a Llama-2 model with a 50% larger vocabulary (**2.2×** Telugu at the
  same speed per token), and across **7 models from 4 families** Indian-language capacity ranks with tokens per word
  (ρ 0.74–0.93), not with model size.
- **In production terms:** under random traffic at 8 requests/s, Telugu users wait up to **4 s** for the first word
  on Qwen3-4B + copier and **0.16 s** on Gemma 4. Pick the model by tokenizer for capacity; use the copier for
  latency at low load. **IndicRoute** sizes the fleet (users per GPU for a language mix).
- **Traceable:** pre-registered tests, append-only raw logs, and a [claim ledger](docs/CLAIMS.md) row for every
  number. A paper is in preparation.

## Main results

Speed-up over plain decoding (higher is better) on Qwen3, greedy decoding, 256-token answers.
*Dravidian* = Tamil, Telugu, Kannada, Malayalam.

| System | Dravidian, 1 user | Dravidian, 8 users | English, 1 user | Evidence |
|---|---|---|---|---|
| Public EAGLE-3 head (English) | 0.97–1.03× | 0.86–0.91× | 1.95× | Confirmed, 8B |
| Public EAGLE-3 head (Hindi/Gujarati) | 0.97–1.12× | 0.85–0.96× | 1.34× | Confirmed, 8B |
| DFlash (strongest learned drafter) | 1.11–1.56× | 0.76–1.00× | **2.26×** | Confirmed, 4B |
| Stock n-gram copier | 2.97–3.11× | 1.95–2.17× | 1.40× | Confirmed, 4B |
| **Tuned copier** (ours) | 3.40× | **2.58×** | 1.43× | Exploratory, 4B, report items |
| **Indian draft head** (ours) | 2.91× | 2.32× | 1.17× | Exploratory, 4B, report items |
| **Hybrid: copier + Indian head** (ours) | **3.73×** | 2.22× | 1.44× | Exploratory, 4B, report items · fails under load |

> Confirmed rows: 100 held-out prompts per language × 3 repeats, pass rules [frozen in advance](docs/PREREG.md).
> Our systems: pre-set test on the first 50 report items per language (reused across our exploratory tests), ABBA
> repeats ([C89](docs/CLAIMS.md), [C98](docs/CLAIMS.md)). The hybrid beats the copier only for one user (1.097×,
> bar 1.10) and is slower at 8 and 32 users (0.86×, 0.80×; heat-sensitive), so it fails its pass rule; the tuned
> copier remains the recommended setup. Compare rows within the same evidence type.

**Capacity: many users on one GPU** (exploratory, two passes, answers up to 1,024 tokens). Total words/s one GPU
produces with 96 users:

| System | Tamil | Telugu | Kannada | Malayalam | Hindi | English | Evidence |
|---|---|---|---|---|---|---|---|
| Qwen3-4B, best drafter | 246 | 221 | 206 | 179 | 407 | 1,083 | [C106](docs/CLAIMS.md) |
| Gemma 4 E4B, best setting | **612** | **653** | **501** | **504** | **1,062** | **1,111** | [C106](docs/CLAIMS.md) |
| Gemma 4 / Qwen3-4B | 2.5× | 3.0× | 2.4× | 2.8× | 2.6× | 1.0× | |
| Same Qwen3-4B weights, Indian vocabulary: tokens/s vs original | | 0.99–1.00× | | | 0.99× | 0.99–1.00× | [C109](docs/CLAIMS.md) |

> The last row isolates the tokenizer: adding 24,000 Indian word tokens leaves the model's speed per token unchanged,
> so words/s rise with the tokens saved (2.9× Telugu, 2.0× Hindi). Our short retraining of the swapped model lost
> answer quality ([C92](docs/CLAIMS.md)), so this shows the size of the prize, not a ready model.

**Across 7 models from 4 families** (exploratory, fixed 512-token answers, 64 users, [C114](docs/CLAIMS.md)):
capacity follows tokens per word, not model size.

| Model (family) | Telugu words/s | Tokens per Telugu word | Tamil words/s | Tokens per Tamil word |
|---|---|---|---|---|
| Sarvam-1 (Sarvam, 2.5B) | **2,208** | 2.1 | **2,181** | 2.2 |
| Gemma 4 E4B (Gemma) | 1,089 | 2.8 | 1,316 | 2.4 |
| Qwen3-4B (Qwen) | 277 | 11.4 | 313 | 10.1 |
| Qwen2.5-7B (Qwen) | 207 | 11.4 | 239 | 10.1 |
| Qwen3-8B (Qwen) | 131 | 11.4 | 149 | 10.1 |
| Tamil-LLaMA-7B (Llama-2) | 126 | 8.1 | 596 | 1.8 |
| OpenHathi-7B (Llama-2) | 44 | 19.6 | 86 | 10.9 |

**Latency under random traffic** (Telugu, Poisson arrivals, exploratory, [C113](docs/CLAIMS.md)):

| Requests/s | 4 | 8 | 12 |
|---|---|---|---|
| Qwen3-4B + copier: words/s per user · first word (p90) | 9.6 · 0.62 s | 4.1 · **4.0 s** | 3.4 · **7.4 s** |
| Gemma 4 E4B + copier: words/s per user · first word (p90) | 36.4 · 0.12 s | 28.9 · **0.16 s** | 20.6 · **0.22 s** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-load-dark.svg">
  <img alt="DFlash speed-up at 1, 8 and 32 users. English 2.26, 1.33, 0.73; Hindi 1.82, 1.16, 0.69; Tamil 1.56, 1.00, 0.51; Telugu 1.50, 0.96, 0.53; Kannada 1.30, 0.88, 0.51; Malayalam 1.11, 0.76, 0.40" src="docs/assets/confirm-load-light.svg" width="100%">
</picture>

## Objective

**Inference engineering** is the work of making a trained model answer faster and cheaper on real hardware,
without changing its answers: batching, memory, kernels, and the decoding algorithm itself. Its main cost is
that a large language model writes **one token per forward pass**, and each pass is limited by reading the
weights from memory, not by compute.

**Speculative decoding** breaks that limit. A cheap drafter proposes the next *k* tokens; the target model scores
all *k* in **one** forward pass and keeps the longest prefix it agrees with, plus one token of its own. Output is
unchanged (exactly, under greedy decoding; in distribution, under rejection sampling). The gain depends on one
number, **τ, the tokens accepted per step**, and on what drafting and verifying cost at the current load.

**This project asks** whether that works for the languages where generation is most expensive. Indian scripts
cost 4–7× more tokens per sentence, so they should benefit most, but they also break the assumptions drafters are
built on. The goals: (1) measure it rigorously in production engines under load, (2) explain it from the
tokenizer up, (3) build drafters that close the gap, and (4) turn the findings into a sizing tool: how many users
one GPU can serve for a given language mix, and which model to deploy.

For researchers: definitions, estimators, the mechanism, training recipe, algorithms, protocol and threats to
validity are in the **[technical summary](docs/TECHNICAL.md)**.

## What we built

| System | What it does | Result | Code |
|---|---|---|---|
| **IndicSpec-Bench** | Same content in 6 languages × 4 tasks (chat, QA, summaries, translation); pilot / tuning / report splits; checksummed | Fair cross-language comparison | [`data/`](src/indicspec/data/) |
| **Measurement harness** | Launches vLLM/SGLang, drives 1–96 concurrent users (closed-loop or random arrivals), logs every request, GPU energy and heat; VRAM guard against silent memory spill | 32,400-request confirmatory sweep, 0 cells lost | [`harness/`](src/indicspec/harness/) |
| **Tuned copier** | vLLM suffix decoding + adaptive verification (drafts less when the GPU is busy) | 1.37× over the stock copier at 1 user, 2.23× at 8; passes on Qwen3-4B, 8B, Gemma 4 | [`arms.yaml`](configs/arms.yaml) A7 |
| **Byte-completion drafter** | Finishes half-written letters when there is nothing to copy (vLLM plug-in) | +4–7%: real, but under our 10% bar | [`vllm_bytecomp2.py`](src/indicspec/drafters/vllm_bytecomp2.py) |
| **`fastserve`** | Measures every safe setting on *your* model and prompts, picks the fastest that is never slower | Picks the right setting on two unseen models | [`fastserve.py`](src/indicspec/fastserve.py) |
| **Indian training set** | 92,400 licence-clean prompts, leakage-checked against the benchmark; Qwen3's own answers, audited for loops and wrong language | 44,796 Indian-head conversations | [`train_data.py`](src/indicspec/drafters/train_data.py) |
| **Indian draft head** | EAGLE-3 head for Qwen3-4B trained on Qwen3's own Indian-language answers | **4.15 tokens per step** on Dravidian report items (4.3–4.5 on tuning; public heads: 1.1–1.25) | [`d035_train.sh`](scripts/d035_train.sh) |
| **Hybrid drafter** | Per request: copy when the answer repeats the input (10+ token match), else use the head; skips the head on copy steps | 1.097× the tuned copier at 1 user, 0.80–0.86× under load (fails) | [`vllm_hybrid.py`](src/indicspec/drafters/vllm_hybrid.py) |
| **`speccheck`** | Checks whether an EAGLE-3 head's pruned draft vocabulary can draft a language: token and character-start coverage, oracle ceiling, warning | Public Qwen3-8B heads: 0.0–6.2% of Dravidian character starts, ceiling 1.45–1.74 vs 3.99 ([C112](docs/CLAIMS.md)) | [`speccheck.py`](src/indicspec/tokens/speccheck.py) |
| **`taxcheck`** | Measures any tokenizer's cost per language (GPT-4/4o via tiktoken, any Hugging Face model) on parallel text | Reproduces published GPT-4, GPT-4o and Sarvam figures within 0.1 | [`taxcheck.py`](src/indicspec/tokens/taxcheck.py) |
| **Drafter governor** | Hybrid whose head runs only when a per-batch-size bandit measures it faster | Fails under load (0.88×/0.80× the copier); diagnostic: carrying a head costs speed even when idle, so the load-aware choice belongs in routing | [`governor.py`](src/indicspec/drafters/governor.py) |
| **IndicRoute** | OpenAI-compatible router (picks a server per request by script and measured load) + capacity calculator (users per GPU for a language mix and speed target) | Router overhead 0–5% on a live vLLM server; calculator: Gemma 4 needs 1.9–3.6× fewer GPUs than Qwen3-4B + copier for a Hindi/English/Telugu mix at 10 words/s per user (ranges over two passes, [C107](docs/CLAIMS.md)) | [`route/`](src/indicspec/route/) |
| **Vocabulary swap** (research) | Adds 24,000 Indian word tokens to Qwen3-4B and retrains only new rows + adapters | 0.39× tokens per word, but quality drops; our three short recipes (≤3 GPU-hours) did not hold it (no-go) | [`d037_swap.py`](scripts/d037_swap.py) |

**Use today:** on vLLM, the tuned copier
`{"method": "suffix", "num_speculative_tokens": 24, "enable_adaptive_verification": true}` with
`--attention-backend TRITON_ATTN`; on another model, run `python -m indicspec.fastserve tune --model <path>`.

## How the fixes work: architecture and execution

Every fix plugs into one of three places: **inside the engine's decode loop** (drafters), **in front of the
engine** (routing), or **in the model itself** (tokenizer).

```mermaid
flowchart LR
  U["Users and traffic"] --> R["IndicRoute<br/>script detection, capacity curves, routing"]
  R --> A["vLLM server A<br/>Gemma 4, Indian-friendly tokenizer"]
  R --> B["vLLM server B<br/>Qwen3 + tuned copier"]
  B --> P
  subgraph loop["Inside one engine, every decode step"]
    P["Drafter proposes k tokens<br/>copier, byte completion, EAGLE-3 head, hybrid, governor"] --> AV["Adaptive verification<br/>smaller k when the GPU is busy"]
    AV --> TV["Target checks all k tokens<br/>in one forward pass"]
    TV --> AC["Keep the longest agreeing prefix"]
  end
  T["Tokenizer: tokens per word<br/>vocabulary swap D-037, D-042"] -.->|sets how many steps an answer needs| TV
```

**Execution.** Each fix had a design and a pass rule written in [DECISIONS](docs/DECISIONS.md) *before* its data,
was tuned on the tuning split, and was then tested once on report items with ABBA ordering and heat control.

| # | Fix (decision) | Idea | Result | Verdict |
|---|---|---|---|---|
| 1 | Tuned copier (D-032) | vLLM suffix decoding, 24 draft tokens, adaptive verification (`TRITON_ATTN` on sm_120) | 1.37× the stock copier at 1 user, 2.23× at 8; works on Qwen3-4B/8B, Gemma 4 | **Adopted** |
| 2 | Script-aware copier (D-032) | Copier that matches whole Indian characters | Below the tuned copier at 1 user | No-go |
| 3 | Byte completion (D-034) | Finish half-written letters from a byte table when nothing can be copied | +4–7%, under the 10% bar | No-go |
| 4 | `fastserve` (D-033) | Measure every safe setting on the user's model and prompts, keep the fastest never-slower one | Picks correctly on two unseen models | **Adopted** |
| 5 | Indian EAGLE-3 head (D-035) | Train a head on Qwen3's own 92k Indian-language answers (online hidden states) | τ 4.15 vs 1.1–1.25; 2.91× over plain at 1 user | Real, but 0.86–0.97× the copier at every load |
| 6 | Hybrid copier + head (D-035) | Copy when the match runs 10+ tokens, else the head | 1.097× copier at 1 user (bar 1.10); 0.86× / 0.80× at 8 / 32 | **Fails** |
| 7 | Text-level drafting (D-036) | Draft words with a low-fertility model, re-tokenise | Drafters too slow or inaccurate | No-go |
| 8 | Vocabulary swap (D-037) | Add 24k Indian word tokens, train new rows + LoRA | 0.39× tokens per word, quality drops in 3 short recipes | No-go (as a model) |
| 9 | Drafter governor (D-039) | Bandit turns the head on/off per batch size from measured tokens/ms | 0.88× / 0.80× copier at 8 / 32; head costs speed even when idle | **Fails** → move the choice to routing |
| 10 | IndicRoute (D-040) | Route per request by script and load; size the fleet from capacity curves | Router overhead 0–5%; model choice beats routing (adds 1–4%) | **Adopted** (as sizing tool) |
| 11 | Same weights, Indian vocabulary (D-042) | Serve the swapped model at fixed answer length | Same tokens/s → 2.9× Telugu words/s | Confirms the tokenizer lever |

<details><summary><b>Engineering design</b></summary>

```mermaid
flowchart LR
  D[Frozen benchmark<br/>6 languages × 4 tasks] --> S[Sweep runner<br/>resumable, ABBA order]
  C[YAML config] --> S
  S --> G{VRAM guard}
  G --> E[vLLM 0.34 · SGLang 0.5.23<br/>+ our drafter plug-ins]
  S --> L[Load generator<br/>1–96 users · Poisson] --> E
  E -->|per-request acceptance<br/>+ output tokens| R[(Append-only raw logs)]
  T[GPU energy + temperature] --> R
  R --> A[Bootstrap CIs · Holm<br/>pre-registered verdicts] --> F[Tables · figures · claim ledger]
```

- **Pre-registered:** hypotheses, thresholds and pass rules frozen before the data ([PREREG](docs/PREREG.md)).
- **Fair:** same prompts, memory policy and concurrency for every system; ABBA order and cool-down to 78 °C
  against laptop thermal drift; acceptance recomputed identically on both engines.
- **Safe on 24 GB:** the VRAM guard refuses runs that would spill into system RAM (it caught SGLang at 24.1 GB).
- **Lossless:** outputs checked against plain decoding; differences traced to bf16 near-ties that plain decoding
  shows too ([Amendment 2](docs/PREREG.md)).
- **Bugs found on the way:** SGLang's n-gram cache leaks across requests (inflated English 0.97× → 3.8×); vLLM's
  CUDA graph ran all 24 draft steps when 5 were asked for; WSL2 needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1`.
  Full log: [ENGINE_STATUS](docs/ENGINE_STATUS.md) · [DECISIONS](docs/DECISIONS.md).

</details>

## Key findings

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/token-tax-dark.svg">
  <img alt="Tokens needed vs English for the same content. Hindi 4.46×, Tamil 6.18×, Kannada 6.95×, Telugu 7.02×, Malayalam 7.31×" src="docs/assets/token-tax-light.svg" width="100%">
</picture>

1. **The token tax is real:** Hindi 4.5×, Malayalam 7.3× the tokens of English; 52% (Hindi) to 81% (Telugu) of
   tokens are fragments of one letter. Qwen3's 151k vocabulary has only 14 whole Telugu letters.
2. **The drafter ranking flips with the language.** DFlash wins English (2.26×) but keeps only 46–66% of its
   acceptance on Dravidian text; the copier wins Dravidian (~3×) because letter-fragments repeat.
3. **Load decides whether speculation pays.** DFlash stops helping at 8–16 users on Dravidian, 32 on English.
4. **Pruned vocabularies set a hard ceiling.** Public EAGLE-3 heads cover 0–12.6% of the tokens that start a
   Dravidian letter, so even a perfect head is capped at 1.46–1.75 tokens per step.
5. **The tokenizer decides.** Across 17 open models, the copier's Dravidian advantage shrinks from 2.05×
   (Qwen3) to 1.03–1.12× (Sarvam, Gemma 4), whose tokenizers need 2.5–3 tokens per word instead of 11.7.
6. **Different tasks need different drafters.** Copying wins summaries and QA (up to 6×); our head wins
   translation (2.5× vs 1.3×). The hybrid exists to pick per request.
7. **Speculation refunds delay, not compute.** On this laptop GPU a step costs ~10 ms fixed + 0.14 ms per token
   in the batch (Qwen3-4B, fitted; 8B: 19 ms + 0.24 ms, holdout error ~20%), so the acceptance needed to break
   even rises with load. With 32 users, Gemma 4 E4B (3 tokens per Telugu word) without a drafter is 1.9–2.6×
   faster per user on Dravidian text than Qwen3-4B (11 tokens per word) with its best drafter (2.4–3.8× with the
   copier on both); with one user the drafter wins. Same session, fresh prompts, two repeats; Gemma's
   translations also score higher (exploratory, [C96, C99, C100](docs/CLAIMS.md)).
8. **Capacity, not speed, is where the tokenizer pays.** With 96 users one GPU produces 2.4–3.0× (Dravidian) and
   2.6× (Hindi) more words/s with Gemma 4 E4B than with Qwen3-4B + its best drafter, and about the same on English;
   two passes agree (median 0.99). Under random arrivals Qwen3-4B + copier saturates on Telugu at ~207 words/s and
   first words take 4–7 s; Gemma stays under 0.22 s. Routing between the two models per request adds only 1–4%:
   the model choice is the decision that matters (exploratory, [C106–C108, C113](docs/CLAIMS.md)).
9. **The tokenizer itself sets capacity.** Same Qwen3-4B weights with a 24,000-token larger Indian vocabulary: GPU
   tokens/s 0.99–1.00× the original at 1–96 users, so words/s rise 2.9× (Telugu), 2.0× (Hindi). Comparing Gemma and
   Qwen with English as control leaves 2.6–3.5× of Gemma's lead, close to its 3.5–4.3× tokens-per-word advantage
   (exploratory, [C109, C110](docs/CLAIMS.md)). The swap itself lost answer quality in our short training (C92).
   It is not specific to Qwen: OpenHathi-7B (Llama-2) with the same 24,000 words added (+50% vocabulary) runs at
   0.96–1.01× its tokens/s, so 2.2× Telugu words/s; across 7 models from 4 families, Indian-language words/s rank
   with tokens per word (ρ 0.74–0.93) and not with size, and Tamil-LLaMA alone serves 4.7× more Tamil than Telugu
   words at the same token speed ([C114, C115](docs/CLAIMS.md)).
10. **Holds under other settings:** sampling, 1,024-token answers and SGLang give the same picture. Thinking mode
   differs: Qwen3 reasons in English even when asked in Tamil.

<details><summary>Detailed tables (confirmatory)</summary>

| Speed-up, Qwen3-4B, 1 user (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram copier | 1.40 [1.31, 1.48] | 2.31 [2.14, 2.47] | 3.11 [2.85, 3.36] | 3.00 [2.75, 3.25] | 3.11 [2.85, 3.38] | 2.97 [2.73, 3.21] |
| DFlash | 2.26 [2.11, 2.42] | 1.82 [1.74, 1.91] | 1.56 [1.49, 1.62] | 1.50 [1.46, 1.54] | 1.30 [1.26, 1.34] | 1.11 [1.09, 1.13] |

| Speed-up, Qwen3-8B, 1 user (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| English EAGLE-3 head | 1.95 [1.90, 2.00] | 1.18 [1.16, 1.19] | 1.00 [0.99, 1.01] | 1.03 [1.02, 1.04] | 1.02 [1.01, 1.03] | 0.97 [0.96, 0.98] |
| Hindi/Gujarati EAGLE-3 head | 1.34 [1.31, 1.37] | 1.75 [1.73, 1.78] | 0.99 [0.98, 1.00] | 1.12 [1.11, 1.13] | 1.07 [1.06, 1.08] | 0.97 [0.96, 0.97] |
| DFlash | 2.28 [2.15, 2.42] | 1.70 [1.65, 1.76] | 1.29 [1.26, 1.32] | 1.13 [1.11, 1.15] | 1.24 [1.21, 1.26] | 0.96 [0.95, 0.97] |

Pre-registered verdicts over both models: H1 confirmed · H2, H3 inconclusive · H4 confirmed · G1 yes · G2 no.
Everything else (load curves, energy, task breakdown, thinking mode, 17-model test, pilot runs):
**[final report](docs/REPORT/final-report.md)** · [claim ledger](docs/CLAIMS.md).

</details>

## What's new here

Checked against prior work (arXiv and conference proceedings, 2026-12-01 to 12-02):

| Finding | Status | Closest prior work |
|---|---|---|
| A good-tokenizer model without a drafter beats a high-fertility model with its best drafter once many users share the GPU (crossover between 8 and 32 users) | **New**, nothing similar found | Token-tax counts ([arXiv 2611.13058](https://arxiv.org/abs/2611.13058)) measure tokens, not serving |
| Same weights with a 24,000-token larger Indian vocabulary run at the same tokens/s under 1–96 users, in two model families (Qwen3, Llama-2), so the tokenizer alone sets 2–3× of capacity; across 7 models capacity ranks with tokens per word | **New** under serving load | Vocabulary extension with modest single-user speed-ups ([In-Place Tokenizer Expansion](https://arxiv.org/pdf/2607.15232), [ZeTT](https://arxiv.org/pdf/2405.07883)) |
| Speculation refunds the token tax's latency, not its compute | **New** framing | Linear step-cost models ([SmartSpec](https://arxiv.org/html/2406.14066v1)); speculation fading at high batch ([MagicDec](https://arxiv.org/abs/2408.11049)) |
| Dravidian scripts under 1/8/32 users in production engines; character-start coverage of EAGLE-3 draft vocabularies; copier wins because byte fragments repeat | Partly new | Hindi/Gujarati EAGLE-3 head ([SwitchXDDD](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b)), fertility-aware n-gram drafting for Ukrainian ([DictSpec](https://aclanthology.org/2026.unlp-1.15/)), batch-1 multilingual studies ([arXiv 2605.30580](https://arxiv.org/html/2605.30580v1)) |
| Load-aware speculation, vocabulary retrofits, token-tax tools, cross-tokenizer drafting | Already known; we use or reproduce them | vLLM adaptive verification, [Nightjar](https://arxiv.org/html/2512.22420v2), [Tejaswi et al. 2024](https://arxiv.org/html/2406.14670v2), [tokentax](https://pypi.org/project/tokentax/), [TokenTiming](https://arxiv.org/abs/2510.15545) |

**Upstream contributions (vLLM):**

| What | Link | Status |
|---|---|---|
| Docs: suffix decoding for languages whose text costs many tokens | [PR #71532](https://github.com/vllm-project/vllm/pull/71532) (closes [#71514](https://github.com/vllm-project/vllm/issues/71514)) | In review |
| Feature: warn when an EAGLE-3 draft vocabulary cannot draft the served language | [Issue #71515](https://github.com/vllm-project/vllm/issues/71515) | In vLLM's backlog; independently reproduced and extended to Chinese, Japanese, Korean, Thai, Arabic, Hebrew and Russian by other contributors; a training-side fix is proposed in [speculators#1494](https://github.com/vllm-project/speculators/pull/1494) |
| `vllm bench draft-coverage`: per-language coverage, ceiling ratio and token cost of a head's draft vocabulary (part 1 of #71515) | [PR #72257](https://github.com/vllm-project/vllm/pull/72257) | Draft, awaiting maintainer review |
| Survey of public EAGLE-3 heads on Indian languages (D-046) | [Comment on #71515](https://github.com/vllm-project/vllm/issues/71515#issuecomment-7495425822) | Posted |
| Coverage check validated against independent L4 measurements: flagged all 10 measured slowdowns (D-047) | [Comment on #71515](https://github.com/vllm-project/vllm/issues/71515#issuecomment-7502399639) | Posted |
| vLLM's spec-decode acceptance counters count drafts accepted after a request stops; minimal repro and cause (D-047) | [Comment on #71515](https://github.com/vllm-project/vllm/issues/71515#issuecomment-7502679087) | Posted |
| Draft-language metadata that the coverage check will read | [RFC #72243](https://github.com/vllm-project/vllm/issues/72243) (by another contributor, building on #71515) | Open |
| Standing cost of a loaded EAGLE-3 head under load (0.91–0.93× of target-only even with drafting off) | [Comment on PR #72106](https://github.com/vllm-project/vllm/pull/72106) | Discussion |

The adaptive-verification startup failure on sm_120 was already reported upstream ([#62094](https://github.com/vllm-project/vllm/issues/62094), fix in [#62154](https://github.com/vllm-project/vllm/pull/62154)). Drafts: [docs/upstream](docs/upstream/README.md).

## Reproduce

```bash
git clone https://github.com/pratx1906/indicspec && cd indicspec
uv sync --extra analysis --extra data
make test      # CPU tests (what CI runs)
make data      # rebuild the benchmark from pinned sources, verify sha256
make figures   # regenerate the charts

# GPU, Linux or WSL2
bash env/install_engines.sh all                           # vLLM and SGLang, separate venvs
bash scripts/sweep.sh configs/confirm_vllm_4b.yaml        # a full sweep (resumable)
bash scripts/datacenter_run.sh h100                      # paper's core experiments on another GPU
python -m indicspec.fastserve tune --model <snapshot>     # pick the fastest safe setting

# Capacity curves and IndicRoute
python -m indicspec.analysis.capacity_curves "capacity_d04[01]_*" --out curves.json
python -m indicspec.route capacity --curves curves.json --mix hi=0.5,en=0.3,te=0.2 --target 10 --users 1000
python -m indicspec.route serve --curves curves.json   --backend "gemma=http://localhost:8001,gemma-4-e4b,gemma-4-e4b|A0"   --backend "qwen=http://localhost:8002,qwen3-4b,qwen3-4b|A7"      # OpenAI-compatible router on :8000
```

<details><summary>Repository layout</summary>

```text
src/indicspec/
  tokens/      byte-level BPE · token classes · draft-vocabulary coverage
  harness/     server launcher · VRAM guard · load generator · sweep runner · telemetry · equality checks
  analysis/    token tax · oracle ceiling · per-position acceptance · confirmatory tests · figures
  data/        IndicSpec-Bench builders
  drafters/    our vLLM plug-ins (copier variants, byte-completion, hybrid, governor) · Indian training set + audit
  route/       IndicRoute: script detection · capacity curves + calculator · OpenAI-compatible router
  fastserve.py one-command tuner
configs/  results/raw (append-only) · results/tables  docs/ (brief · prereg · decisions · claims · report · paper1)
scripts/  tests/  env/
```

</details>

## Status

> [!NOTE]
> **1 December 2026.** The study and the fix experiments are finished. The tuned copier is the recommended drafter.
> The Indian draft head + hybrid (D-035), text-level drafting (D-036), a vocabulary swap (D-037) and a load-aware
> drafter governor (D-039) were each tested against rules fixed in advance and did not beat it under load. Capacity
> curves, IndicRoute and a same-weights vocabulary test (D-040 to D-043) show that the tokenizer sets how many users
> a GPU holds; under random arrivals the gap shows up as seconds of waiting. **Now:** writing the paper (not yet public).

> [!IMPORTANT]
> **Data-centre results: pending.** Every number here comes from one laptop GPU (RTX 5090 Laptop, 24 GB). The core
> experiments (capacity, same-weights swaps, 7-model test, random arrivals) rerun on a data-centre GPU with one
> command, `bash scripts/datacenter_run.sh <tag>` ([guide](docs/DATACENTER.md)); results will be added here and in
> the paper when available.

- [x] Benchmark, token tax, fragmentation, vocabulary ceiling
- [x] Pre-registered tests on Qwen3-4B and Qwen3-8B (vLLM) · SGLang cross-check · 17-model test
- [x] Robustness: sampling, long answers, thinking mode, sampler correctness (4B)
- [x] Fixes: tuned copier, script-aware copier, byte-completion, `fastserve`
- [x] Indian draft head + hybrid: pre-set report-item test, fails under load (D-035)
- [x] Text-level drafting replay (D-036) · vocabulary swap kill test and probes (D-037): no-go
- [x] Tokenizer-vs-speculation comparison and cost model on Qwen3-8B (C95, C96)
- [x] Drafter governor (D-039): fails under load; standing cost of carrying a head
- [x] Capacity curves 1–48 users + IndicRoute router and calculator (D-040)
- [x] Second capacity pass, six languages, 1–96 users; light Poisson arrivals (D-041) · same-model tokenizer test (D-042)
- [x] Saturating Poisson arrivals (D-043) · Paper 1 draft (in preparation)
- [x] Cross-family test: 7 models, 4 families; same-weights swap on Llama-2 (D-044)
- [x] Second pass of the 7-model test: measurements reproduce, ranking holds, intervals wide (D-045)
- [x] Survey of 30 public EAGLE-3 heads on Indian languages, CPU only (D-046)
- [x] Coverage check vs independent L4 measurements; vLLM acceptance-counter overcount found (D-047)
- [ ] Data-centre GPU rerun ([guide](docs/DATACENTER.md)) · Paper 1 rewrite and submission · English-only control head

<details><summary>Engine × drafter support</summary>

| Arm | Drafter | vLLM 0.34 | SGLang 0.5.23 |
|---|---|:---:|:---:|
| A0 | none (baseline) | ✅ | ✅ |
| A1 | n-gram copier | ✅ | ✅ |
| A3 | [RedHatAI Qwen3-8B EAGLE-3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) (English) | ✅ | ❌ unsupported variant |
| A4 | [SwitchXDDD EAGLE-3](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b) (Hindi/Gujarati) | ✅ | ✅ |
| A5 | [z-lab DFlash](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) | ✅ | ✅ |
| A7 | tuned copier (suffix + adaptive verification) | ✅ | ❌ fixed draft count |
| A9, A10 | byte-completion (ours) | ✅ | ✅ corpus variant |
| A11, A12 | Indian draft head · hybrid (ours) | ✅ | not yet |

</details>

<details><summary>Limitations</summary>

- One laptop GPU (RTX 5090 Laptop, 24 GB, 175 W) under WSL2: absolute speeds will differ on data-centre GPUs.
- Pre-registered tests cover Qwen3 only; other models are exploratory.
- vLLM is the main engine; SGLang is a cross-check. Load is mostly closed-loop; random (Poisson) arrivals are checked
  exploratorily.
- Gemma 4 vs Qwen3 changes the whole model, not only the tokenizer; the same-weights vocabulary test and an English
  control ([C109, C110](docs/CLAIMS.md)) isolate the tokenizer's share (most, not all, of the gap).
- Greedy, thinking off, 256 tokens in the confirmatory runs; other settings checked exploratorily.
- "Lossless" up to bf16 near-ties, which plain decoding shows too.
- Answer quality measured only by automatic proxies; chat prompts are machine-translated and need native review.

</details>

**Related work:** phrase-level drafting for Indic text ([arXiv 2611.12464](https://arxiv.org/abs/2611.12464)) ·
DictSpec ([UNLP 2026](https://aclanthology.org/2026.unlp-1.15/)) · DFlash ([arXiv 2602.06036](https://arxiv.org/abs/2602.06036)) ·
SPEED-Bench ([arXiv 2604.09557](https://arxiv.org/abs/2604.09557)).

**Licence:** code [Apache-2.0](LICENSE); benchmark sources keep their own licences (this repo ships builders and
checksums, not their text). Cite via [`CITATION.cff`](CITATION.cff).
