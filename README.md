<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="IndicSpec: the word Telugu is 2 tokens in English but తెలుగు is 9 tokens for Qwen3" src="docs/assets/banner-light.svg" width="100%">
</picture>

**How well does speculative decoding survive Indic scripts, why not, and how to fix it**<br>
EAGLE-3 · DFlash · n-gram drafters &nbsp;·&nbsp; vLLM · SGLang &nbsp;·&nbsp; Tamil · Telugu · Kannada · Malayalam · Hindi · English &nbsp;·&nbsp; one 24 GB laptop GPU

[![CI](https://github.com/pratx1906/indicspec/actions/workflows/ci.yml/badge.svg)](https://github.com/pratx1906/indicspec/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-final%20test%20running-eda100)
![Python](https://img.shields.io/badge/python-3.11%2B-2a78d6)
![vLLM](https://img.shields.io/badge/vLLM-0.34.0-2a78d6)
![SGLang](https://img.shields.io/badge/SGLang-0.5.23-2a78d6)
![GPU](https://img.shields.io/badge/GPU-RTX%205090%20Laptop%20%C2%B7%20sm__120-1baf7a)
[![License](https://img.shields.io/badge/license-Apache--2.0-52514e)](LICENSE)

[In one minute](#in-one-minute) · [Journey](#the-journey) · [What to use](#what-should-i-use) · [Short version](#the-short-version) · [New: Indic draft head](#new-a-trained-indic-draft-head--copier-hybrid-d-035-in-testing) · [Results](#results) · [Why it happens](#why-it-happens) · [Engineering](#engineering) · [Status](#engine--drafter-status) · [Reproduce](#quickstart) · [Roadmap](#roadmap) · [Docs](docs/README.md)

</div>

---

> [!NOTE]
> **Status, 30 November 2026.** The research study is finished (two pre-registered tests on Qwen3-4B and 8B).
> The fixes we built are working; the newest one, our own Indian-language draft head, is **in its final test**.
> Every number on this page traces to a raw log through the [claim ledger](docs/CLAIMS.md).
> *Confirmed* = test and pass rule [frozen in advance](docs/PREREG.md). *Exploratory* = strong hint, not proof.

## In one minute

**The problem.** AI chatbots write one small word-piece (a *token*) at a time. Indian languages need **4–7× more
tokens than English** for the same sentence, so answers in Tamil, Telugu, Kannada, Malayalam and Hindi are slower
and cost more.

**The usual fix.** *Speculative decoding*: a fast helper (a *drafter*) guesses the next few tokens and the big
model checks them all at once. Right guesses mean several tokens for the price of one, with the same answer.

**What we found.**
- The drafters people actually deploy were built for English. On Dravidian languages the popular trained ones give
  **almost no speed-up (0.97–1.12×)**, and the strongest one gets **slower than no drafter** once 8 users share the GPU.
- The reason is the tokenizer: most Tamil or Telugu tokens are **pieces of a single letter**, and English-trained
  drafters cannot even propose them.
- Surprisingly, a **simple "copy from earlier text" drafter works best** on Dravidian text (~3×), because those
  letter-pieces repeat a lot.

**What we built.**
- A **tuned copier setup** that is 1.4× faster again on Dravidian text and holds up under load (passes on 3 models).
- **`fastserve`**, one command that measures every safe setting on your GPU and picks the fastest.
- **Our own Indian-language draft head** for Qwen3-4B, plus a **hybrid** that copies when the answer repeats the
  input and uses the head otherwise: **3.8× faster than no drafter, 1.26× faster than the best previous setup**
  (one user, tuning test). Final test running now.

## The journey

| # | Step | What happened | Evidence |
|---|---|---|---|
| 1 | **Measure the problem** | Qwen3 needs 4.5× (Hindi) to 7.3× (Malayalam) the tokens of English; 52–81% of Indian-language tokens are fragments of one letter. | Confirmed · [why it happens](#why-it-happens) |
| 2 | **Test the drafters people use** | On Qwen3-4B and 8B, in vLLM under real load: copier ~3× on Dravidian (1.4× English); DFlash 2.3× English but 1.1–1.6× Dravidian and slower than nothing at 8+ users; public EAGLE-3 heads ~1.0× on Dravidian. | Confirmed · [results](#results) |
| 3 | **Explain why** | The EAGLE-3 heads' vocabularies hold 0–12.6% of the tokens that start a Dravidian letter, so even a perfect head is capped at 1.46–1.75 tokens per step. Models with Indian-friendly tokenizers (Gemma 4, Sarvam) make the gap almost vanish. | Confirmed + exploratory |
| 4 | **Check it holds up** | Same picture with sampling, longer answers, a second engine (SGLang) and 17 open models. Thinking mode differs: Qwen3 reasons in English. | Exploratory |
| 5 | **Fix 1: tune the copier** | vLLM's suffix drafter with *adaptive verification* (drafts less when the GPU is busy): **1.37× faster than the old copier** on Dravidian at 1 user, 2.23× at 8 users; passes on Qwen3-4B, Qwen3-8B and Gemma 4. | Exploratory · [D-032](docs/DECISIONS.md), C77–C79 |
| 6 | **Fix 2: fill the copier's gaps** | A byte-completion drafter that finishes half-written letters when there is nothing to copy: real but small (+4–7%), below our 10% bar. | Exploratory · [D-034](docs/DECISIONS.md), C81–C84 |
| 7 | **Fix 3: `fastserve`** | One command measures plain, copier, tuned copier and byte-completion on *your* model and prompts and picks the fastest setting that is never slower. Validated on two models not used elsewhere. | Exploratory · [D-033](docs/DECISIONS.md), C85 |
| 8 | **Fix 4: train our own Indian head** | 92,400 audited, licence-clean prompts; Qwen3-4B's own answers; an EAGLE-3 head that gets **4.3–4.5 tokens per step** on Dravidian text (public heads: 1.1–1.25). A hybrid picks copier or head per request. | **In testing** · [details](#new-a-trained-indic-draft-head--copier-hybrid-d-035-in-testing) |

## What should I use?

| Your situation | Use | Why |
|---|---|---|
| Serving Indian languages on vLLM today | Tuned copier: `{"method": "suffix", "num_speculative_tokens": 24, "enable_adaptive_verification": true}` with `--attention-backend TRITON_ATTN` | Best fully tested setup; faster than no drafter at every load we tested on Qwen3-4B |
| A different model or GPU | `python -m indicspec.fastserve tune --model <path>` | Measures on your hardware and prompts, picks the fastest safe setting |
| Qwen3-4B, few users, mixed tasks | The copier + Indian head hybrid (arm A12) | 1.26× over the tuned copier at 1 user in tuning; final test pending |
| Choosing a drafter in general | Check its vocabulary covers the script, measure per language and at your real load | English benchmark numbers do not carry over |

## The problem in detail

Chatbots write one token (a word piece) at a time. For the same sentence, Indian languages need **4–7× more
tokens than English**, so Indian-language users wait longer and pay more for every answer.

*Speculative decoding* is the standard fix for slow generation: a small, fast **drafter** guesses the next few
tokens and the big model checks all of them in one step. When the guesses are right, you get several tokens for
the price of one, with the same output (up to rare numerical near-ties). IndicSpec asks: **does this trick still work for Tamil, Telugu,
Kannada, Malayalam and Hindi in real serving engines, and if not, why not?**

## The short version

| Question | Answer |
|---|---|
| Do Indian languages cost more tokens? | Yes. With Qwen3, Hindi needs 4.5× the tokens of English and Malayalam 7.3×. Most Dravidian tokens are not even whole letters, just pieces of one. |
| Does speculative decoding still help? | It depends entirely on the drafter. |
| A simple "copy from the prompt" drafter (n-gram) | Works **better** on Dravidian text (~3× faster) than on English (1.4×), because Dravidian tokens are tiny, repetitive pieces that are easy to copy. |
| The strongest learned drafter (DFlash) | Great on English (2.3×), much weaker on Dravidian languages (1.1–1.6×), and **no faster, often slower, than no drafter at all** once 8 or more users share the GPU. |
| Popular EAGLE-3 drafters | Give **essentially no speed-up** on Dravidian text (0.97–1.12×). Their vocabulary was cut down to English-heavy tokens, so they literally cannot propose the start of a Tamil or Telugu letter. |
| Does "thinking mode" change things? | Yes. Qwen3 does its reasoning in English even when asked in Tamil or Hindi, so half the output is English. The copier loses some of its edge and DFlash gains. |
| Is this just a Qwen problem? | Largely. Models with Indian-friendly tokenizers (Gemma 4, Sarvam) need 2.5–3 tokens per Dravidian word instead of 11.7, and the copier's odd advantage almost disappears. |

**Practical takeaway:** before deploying a drafter for Indian languages, check that its vocabulary covers the
script, measure it per language, and measure it at your real load. An English benchmark number does not carry over.

<details><summary>Words used on this page</summary>

- **Drafter / arm:** the guessing method being tested. *A0* is no drafter (the baseline), *n-gram* copies from the
  prompt and earlier output, *EAGLE-3* and *DFlash* are small trained networks.
- **Speed-up:** tokens per second with the drafter ÷ without it, on the same prompts. Below 1× means slower.
- **Acceptance length (τ):** how many tokens the big model accepts per checking step. 1 means no help.
- **Users:** how many requests the GPU is serving at once.
- **Dravidian:** Tamil (ta), Telugu (te), Kannada (kn), Malayalam (ml). Also tested: Hindi (hi), English (en).
- **H1–H4, G1, G2:** the pre-registered hypotheses and gates in [PREREG](docs/PREREG.md).
</details>

## New: a trained Indic draft head + copier hybrid (D-035, in testing)

> [!WARNING]
> Exploratory, **tuning split only**. The design and pass rule were fixed in advance
> ([D-035](docs/DECISIONS.md)), but the pre-set test on report items and the English-only control head are
> still to run. Numbers: [C86, C87, C88](docs/CLAIMS.md).

**What we built**

| Piece | What it is |
|---|---|
| Training set | 92,400 prompts from licence-clean sources (Aya, IndicQA, IndicAlign, XorQA-IN, Wikipedia, UltraChat), checked against the benchmark for leakage; Qwen3-4B's own answers, audited for loops and wrong language. Indic head: 44,796 conversations (Tamil, Telugu, Kannada, Malayalam ~7,300-7,600 each, Hindi 3,000, English 12,000). |
| H-ind head | An EAGLE-3 draft head for Qwen3-4B trained with vLLM Speculators on those answers (1 epoch, 24,689 steps, stopped when accuracy plateaued). Held-out accuracy: next token 0.78, two in a row 0.63, three in a row 0.53. |
| Hybrid drafter | A vLLM plug-in ([`vllm_hybrid.py`](src/indicspec/drafters/vllm_hybrid.py)): per request and step it uses the copier when the copier has a match of 10+ tokens, otherwise the head; the head does not run on steps where every request copies. |

**What it does** (Qwen3-4B, vLLM, tuning split, 16 prompts per language, chat/QA/summaries/translation, 256 tokens)

| Dravidian (ta, te, kn, ml) | 1 user | 8 users | 32 users |
|---|---|---|---|
| Copier (suffix + adaptive verification, previous best) | 3.00× | 2.88× | 2.27× |
| Head alone | 3.02× | 2.09× | 2.08× |
| **Hybrid** | **3.78×** | 2.67× | 2.05× |
| Hybrid ÷ copier [95% CI] | **1.26 [1.19, 1.34]** | 0.93 [0.85, 1.01] | 0.90 [0.79, 1.03] |

Speed-ups are against plain decoding on the same prompts. English at 1 user: hybrid ÷ copier 1.10; Hindi 1.15.

**What we learned**

- The head learned Dravidian text: **τ 4.3-4.5** tokens accepted per step, against 1.10-1.25 for the public
  English-trained EAGLE-3 heads ([C64-C67](docs/CLAIMS.md)).
- The two drafters are good at different things: the copier wins when the answer repeats the input (summaries
  5-6×, QA), the head wins when there is nothing to copy (translation 2.5× vs 1.3×). The hybrid's job is to pick.
- Picking by the copier's learned confidence failed: those statistics only update when the copier is chosen, so
  they froze. Picking by match length works.
- Two engineering fixes on the way: vLLM's captured CUDA graph ran all 24 head steps per iteration (fixed by
  clamping), and skipping the head entirely on copy steps removes its per-step cost.

**Still to do:** the pre-set test on 50 report items per language with ABBA repeats (A0, A7, A11, A12), and the
English-only control head (A13) to show whether the gain comes from the Indian-language training.

## Results

### Main result on Qwen3-4B (confirmatory)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-speedup-dark.svg">
  <img alt="Confirmatory speed-up for one user on Qwen3-4B. n-gram copier: English 1.40×, Hindi 2.31×, Tamil 3.11×, Telugu 3.00×, Kannada 3.11×, Malayalam 2.97×. DFlash: English 2.26×, Hindi 1.82×, Tamil 1.56×, Telugu 1.50×, Kannada 1.30×, Malayalam 1.11×" src="docs/assets/confirm-speedup-light.svg" width="100%">
</picture>

Pre-registered tests on the held-out report split (100 parallel prompts × 3 repeats per cell, 32,400 requests,
0 cells excluded; [verdicts](results/tables/confirm_vllm_4b_verdicts.json); plain-language write-up:
[final report](docs/REPORT/final-report.md)):

- **The ranking of drafters flips with the language.** DFlash, the strongest learned drafter, is best on English
  (2.26×) but keeps only **46–66% of its English acceptance** on Tamil, Telugu, Kannada and Malayalam (H2
  falsified for DFlash). A model-free **n-gram copier gives ~3× on every Dravidian language**, more than twice
  its English gain (acceptance ratio vs English 2.46–2.59, H2 confirmed for n-gram).
- **Where speculation stops paying depends on the language (H4 confirmed).** DFlash stops helping at 8 concurrent
  users on Telugu, Kannada and Malayalam (16 on Tamil) but only at 32 on English. The n-gram copier never stops
  on Dravidian text up to 32 users; on English it stops at 8.
- **Gate G1 (a real language gap): YES.** **Gate G2 (mechanism): NO under the strict pre-registered rule.** For
  the n-gram copier there is no gap to explain (Dravidian beats English). For DFlash the re-weighting test is
  not informative: English positions are 97% Latin letters and punctuation, which are only 3–4% of Dravidian
  positions, so the two token-class mixes barely overlap.
- **Pruned-vocabulary EAGLE-3 heads collapse on Dravidian text (H1 confirmed, Qwen3-8B).** See the next section.
- **Not an engine quirk:** on SGLang 0.5.23, DFlash's acceptance matches vLLM's within 0.04 in every language
  ([C57](docs/CLAIMS.md)). The n-gram copier also favours Dravidian text there (1.7–1.9× vs 0.97× English),
  with more overhead than vLLM's. Along the way: **SGLang's n-gram drafter remembers earlier requests**, which
  inflated a repeated-prompt benchmark from 0.97× to 3.8× on English until the cache was flushed per cell
  ([D-023](docs/DECISIONS.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-load-dark.svg">
  <img alt="DFlash speed-up at 1, 8 and 32 users. English 2.26, 1.33, 0.73; Hindi 1.82, 1.16, 0.69; Tamil 1.56, 1.00, 0.51; Telugu 1.50, 0.96, 0.53; Kannada 1.30, 0.88, 0.51; Malayalam 1.11, 0.76, 0.40" src="docs/assets/confirm-load-light.svg" width="100%">
</picture>

<details><summary>Table view and exploratory breakdowns</summary>

| Speed-up vs no speculation (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram k=8, 1 user | 1.40 [1.31, 1.48] | 2.31 [2.14, 2.47] | 3.11 [2.85, 3.36] | 3.00 [2.75, 3.25] | 3.11 [2.85, 3.38] | 2.97 [2.73, 3.21] |
| n-gram k=8, 8 users | 0.93 | 1.69 | 1.99 | 1.95 | 2.17 | 2.07 |
| n-gram k=8, 32 users | 0.65 | 1.04 | 1.19 | 1.22 | 1.52 | 1.22 |
| DFlash k=15, 1 user | 2.26 [2.11, 2.42] | 1.82 [1.74, 1.91] | 1.56 [1.49, 1.62] | 1.50 [1.46, 1.54] | 1.30 [1.26, 1.34] | 1.11 [1.09, 1.13] |
| DFlash k=15, 8 users | 1.33 | 1.16 | 1.00 | 0.96 | 0.88 | 0.76 |
| DFlash k=15, 32 users | 0.73 | 0.69 | 0.51 | 0.53 | 0.51 | 0.40 |
| Acceptance length, n-gram | 1.47 | 2.61 | 3.71 | 3.64 | 3.81 | 3.62 |
| Acceptance length, DFlash | 3.19 | 2.48 | 2.09 | 2.02 | 1.74 | 1.46 |

Exploratory (not pre-registered), from the same logs via `python -m indicspec.analysis.breakdown`:

- **By task:** the n-gram copier's Dravidian gain comes from tasks whose answers copy the prompt: QA 3.8–4.1×,
  summarisation 3.8–4.1×, chat 2.2–2.4×, translation only 1.3–1.6× (English translation 0.97×).
- **Energy:** at 16 users DFlash spends 1.4–1.9× the GPU energy per Dravidian word of no speculation, while the
  n-gram copier saves 16–28%. At one user, 100 Malayalam words cost 2,502 J without speculation vs 274 J for English.
- **Token classes:** DFlash accepts only 15% of whole-character tokens and ~33% of fragments in Malayalam (65% of
  English positions overall); the n-gram copier accepts 64–71% of Dravidian positions of every script class (whole characters and fragments).

Sources: [`confirm_vllm_4b_confirm.csv`](results/tables/confirm_vllm_4b_confirm.csv),
[`_by_task.csv`](results/tables/confirm_vllm_4b_by_task.csv), [`_energy.csv`](results/tables/confirm_vllm_4b_energy.csv),
[`_class_acceptance.csv`](results/tables/confirm_vllm_4b_class_acceptance.csv) · claims C52–C56, C59

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-tasks-dark.svg">
  <img alt="Exploratory n-gram speed-up by task at one user. QA: English 1.78, Hindi 2.75, Tamil 3.90, Telugu 3.79, Kannada 4.10, Malayalam 3.94. Summarisation: 1.39, 2.92, 4.10, 3.90, 4.01, 3.78. Chat: 1.26, 1.88, 2.21, 2.17, 2.36, 2.20. Translation: 0.97, 1.27, 1.57, 1.56, 1.29, 1.32" src="docs/assets/confirm-tasks-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-energy-dark.svg">
  <img alt="Exploratory GPU energy per output word vs no speculation at 16 users. n-gram: English 1.32, Hindi 0.91, Tamil 0.72, Telugu 0.76, Kannada 0.84, Malayalam 0.83. DFlash: English 1.05, Hindi 1.32, Tamil 1.39, Telugu 1.38, Kannada 1.70, Malayalam 1.86" src="docs/assets/confirm-energy-light.svg" width="100%">
</picture>
</details>

### Qwen3-8B: each EAGLE-3 drafter only speeds up its own language (confirmatory)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/confirm-8b-speedup-dark.svg">
  <img alt="Confirmatory speed-up for one user on Qwen3-8B. English EAGLE-3 head: English 1.95×, Hindi 1.18×, Dravidian 0.97–1.03×. Hindi/Gujarati EAGLE-3 head: English 1.34×, Hindi 1.75×, Dravidian 0.97–1.12×. DFlash: English 2.28×, Hindi 1.70×, Dravidian 0.96–1.29×" src="docs/assets/confirm-8b-speedup-light.svg" width="100%">
</picture>

Same design on Qwen3-8B (4 arms × 6 languages × 1–8 users × 3 repeats, 288 cells; 7 baseline cells excluded by the
pre-registered VRAM rule, each keeping ≥ 2 repeats; [verdicts](results/tables/confirm_vllm_4b+confirm_vllm_8b_verdicts.json)):

- **H1 confirmed.** Both public EAGLE-3 heads draft from a pruned 32k vocabulary. On Tamil, Telugu, Kannada and
  Malayalam they get 1.10–1.25 tokens accepted per step (pre-registered collapse threshold: below 1.5), against
  2.44 for the English head on English. That is under the ceiling predicted from their vocabularies alone
  (see [pruned-vocabulary ceiling](#3--pruned-vocabulary-drafters-hit-a-hard-ceiling) below).
- **The head only helps the language it was built for.** The English head gives English 1.95× and Dravidian
  languages 0.97–1.03×. The Hindi/Gujarati head gives Hindi 1.75× and English 1.34×, but Dravidian languages
  still only 0.97–1.12×. At 8 users both heads make every Dravidian language **slower** (0.85–0.96×).
- **DFlash behaves as on 4B:** English 2.28×, Dravidian 0.96–1.29× at one user, and slower than no speculation
  at 8 users (Malayalam 0.66×; Malayalam is already slightly slower at one user).
- **Verdicts over both models:** H1 confirmed · H2 and H3 inconclusive (n-gram confirmed, DFlash falsified on
  both sizes) · H4 confirmed (pre-registered for 4B; an earlier version counted the 8B DFlash pair, which the
  pre-registration does not cover, and showed "inconclusive", [D-030](docs/DECISIONS.md)) · G1 YES · G2 NO.

<details><summary>Table view</summary>

| Speed-up vs no speculation, Qwen3-8B (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| English EAGLE-3 head k=3, 1 user | 1.95 [1.90, 2.00] | 1.18 [1.16, 1.19] | 1.00 [0.99, 1.01] | 1.03 [1.02, 1.04] | 1.02 [1.01, 1.03] | 0.97 [0.96, 0.98] |
| English EAGLE-3 head k=3, 8 users | 1.58 | 1.01 | 0.86 | 0.91 | 0.89 | 0.86 |
| Hindi/Gujarati EAGLE-3 head k=3, 1 user | 1.34 [1.31, 1.37] | 1.75 [1.73, 1.78] | 0.99 [0.98, 1.00] | 1.12 [1.11, 1.13] | 1.07 [1.06, 1.08] | 0.97 [0.96, 0.97] |
| Hindi/Gujarati EAGLE-3 head k=3, 8 users | 1.16 | 1.43 | 0.86 | 0.96 | 0.92 | 0.85 |
| DFlash k=15, 1 user | 2.28 [2.15, 2.42] | 1.70 [1.65, 1.76] | 1.29 [1.26, 1.32] | 1.13 [1.11, 1.15] | 1.24 [1.21, 1.26] | 0.96 [0.95, 0.97] |
| DFlash k=15, 8 users | 1.37 | 1.09 | 0.83 | 0.76 | 0.82 | 0.66 |
| Acceptance length, English head | 2.44 | 1.35 | 1.14 | 1.18 | 1.18 | 1.16 |
| Acceptance length, Hindi/Gujarati head | 1.53 | 2.00 | 1.10 | 1.25 | 1.19 | 1.10 |
| Acceptance length, DFlash | 3.12 | 2.21 | 1.65 | 1.42 | 1.61 | 1.25 |

Source: [`confirm_vllm_4b+confirm_vllm_8b_confirm.csv`](results/tables/confirm_vllm_4b+confirm_vllm_8b_confirm.csv) · claims C64–C67
</details>

### Robustness: sampling and longer answers (exploratory)

The confirmatory design is greedy with 256 new tokens. Two smaller runs on Qwen3-4B check both choices
([D-026](docs/DECISIONS.md); same report-split prompts and tuned drafters, 1 repeat):

- **Sampling leaves one-user results unchanged and trims the copier's lead under load.** With Qwen3's
  recommended settings (temperature 0.7, top-p 0.8, top-k 20), every speed-up at one user is within 4% of the
  greedy value on the same items, and acceptance length barely moves. At 8 users the n-gram copier's Dravidian
  advantage over English shrinks to 0.82× of its greedy size (English gains a little, Hindi loses 20%); DFlash
  is unaffected ([C68](docs/CLAIMS.md)).
- **Longer answers widen the gains, and the gap stays.** With up to 1,024 new tokens the n-gram copier reaches
  3.7–4.4× on Dravidian text (English 1.47×), and DFlash 2.58× on English but 1.18× on Malayalam. At 8 users DFlash
  still slows Kannada and Malayalam ([C69](docs/CLAIMS.md)).

<details><summary>Table view</summary>

| Speed-up at 1 user (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram, greedy, 256 tokens (confirmatory) | 1.40 | 2.31 | 3.11 | 3.00 | 3.11 | 2.97 |
| n-gram, sampled, 256 tokens | 1.45 [1.33, 1.58] | 2.25 [2.02, 2.50] | 3.14 [2.79, 3.51] | 3.03 [2.69, 3.39] | 3.19 [2.82, 3.59] | 2.97 [2.65, 3.30] |
| n-gram, greedy, 1,024 tokens | 1.47 [1.30, 1.68] | 2.61 [2.24, 3.03] | 3.88 [3.37, 4.42] | 3.84 [3.39, 4.30] | 4.43 [3.90, 4.93] | 3.72 [3.27, 4.19] |
| DFlash, greedy, 256 tokens (confirmatory) | 2.26 | 1.82 | 1.56 | 1.50 | 1.30 | 1.11 |
| DFlash, sampled, 256 tokens | 2.13 [1.96, 2.32] | 1.76 | 1.56 | 1.48 | 1.28 | 1.14 [1.10, 1.17] |
| DFlash, greedy, 1,024 tokens | 2.58 [2.24, 2.96] | 2.01 | 1.86 | 1.72 | 1.48 | 1.18 [1.12, 1.24] |

Sources: [`explore_sampled_vllm_4b_noise.csv`](results/tables/explore_sampled_vllm_4b_noise.csv),
[`explore_long_vllm_4b_noise.csv`](results/tables/explore_long_vllm_4b_noise.csv) · claims C68–C69
</details>

### Thinking mode: Qwen3 reasons in English (exploratory)

With thinking mode on (Qwen3's thinking sampling settings, up to 2,048 tokens), 40 report items per language,
each paired with its thinking-off measurement ([D-028](docs/DECISIONS.md); run in two stages until the estimates
stopped moving):

- **Qwen3 thinks in English even when asked in Tamil or Hindi.** Only 5–7% of the reasoning is in the prompt's
  script, and reasoning is about half of every Indian-language output. That half carries no token tax.
- **The drafters trade places.** The n-gram copier still gets 3.2–3.8 tokens per step on the Indian-language
  answer but only 1.6–1.8 on the English reasoning, so its Dravidian speed-up falls from ~3.0× to ~2.0×. DFlash
  drafts the English reasoning well and gains 8–21% on every Indian language (Malayalam 1.11× → 1.34×).
- **The language gap narrows.** The copier's Dravidian advantage over English shrinks to 0.65× of its
  thinking-off size; DFlash's Dravidian deficit shrinks (Dravidian/English 0.61 → 0.79). For reasoning
  workloads, the confirmatory conclusions apply to the answer text, not to the whole output
  ([C70–C71](docs/CLAIMS.md)).

<details><summary>Table view</summary>

| Speed-up at 1 user, thinking on (on ÷ off, 95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram k=8 | 1.42 (1.01 [0.87, 1.17]) | 1.75 (0.78 [0.71, 0.86]) | 1.95 (0.63 [0.56, 0.73]) | 2.06 (0.68 [0.60, 0.79]) | 2.06 (0.65 [0.58, 0.75]) | 2.05 (0.68 [0.59, 0.79]) |
| DFlash k=15 | 1.95 (0.87 [0.81, 0.94]) | 1.94 (1.10 [1.03, 1.19]) | 1.66 (1.08 [1.00, 1.16]) | 1.71 (1.15 [1.08, 1.23]) | 1.45 (1.11 [1.06, 1.17]) | 1.34 (1.21 [1.14, 1.29]) |
| Reasoning in the prompt's script | 98% | 7% | 7% | 5% | 6% | 5% |
| Reasoning share of output tokens | 76% | 54% | 54% | 47% | 49% | 50% |

Sources: [`explore_thinking_vllm_4b.csv`](results/tables/explore_thinking_vllm_4b.csv),
[`_contrasts.csv`](results/tables/explore_thinking_vllm_4b_contrasts.csv) · claims C70–C71
</details>

### Beyond Qwen: the tokenizer decides (exploratory)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/crossmodel-tokens-dark.svg">
  <img alt="Tokens per Dravidian word by tokenizer: FrontiersMind Lumma/Nandi 2.3, Sarvam-1 2.5, Sarvam-105B/30B 2.6, Gemma 4 3.0, Gemma 1 (Navarasa) 5.1, Tamil-LLaMA 7.2, Qwen3 11.7, OpenHathi 15.7. English is 1.3 to 1.5 for every tokenizer" src="docs/assets/crossmodel-tokens-light.svg" width="100%">
</picture>

A quick test of open models (17 ran, counting Qwen3-4B and Qwen3-0.6B; Indian-built ones included) asked whether the confirmatory n-gram result is
a Qwen quirk ([D-025](docs/DECISIONS.md); 10–20 items per language, 40 for the four reliable models after a convergence top-up; exploratory):

- **The token tax is a tokenizer choice.** One Dravidian word costs 2.3 tokens with FrontiersMind's Lumma,
  2.5–2.6 with Sarvam's, 3.0 with Gemma 4 and 11.7 with Qwen3 ([C60](docs/CLAIMS.md)).
- **The n-gram drafter's Dravidian advantage follows it.** Among models that answer reliably, its gain on
  Dravidian text relative to English falls from 2.05 [1.85, 2.26] (Qwen3-4B) to 1.40 [1.26, 1.55] (Navarasa) to
  1.12 [1.04, 1.21] (Gemma 4) as words get cheaper; Sarvam-1's is 1.03 [0.88, 1.21] (40 items per language,
  [C72](docs/CLAIMS.md)). The confirmatory n-gram result is largely a property of the Qwen tokenizer.
- **Cheap tokens are not the same as good answers.** Gemma 4 E4B gives the best Indian-language answers
  here (QA 0.6–1.0, never cut off). Qwen3-4B answers well but hits a 1,024-token limit in 15–30% of Indian
  answers. Lumma-0.6B has the most efficient tokenizer but repeats the English prompt in 60% of
  Indian-language translations ([C63](docs/CLAIMS.md)).

<details><summary>Table view</summary>

| Model | Tokens per Dravidian word | n-gram gain, Dravidian ÷ English | Indian-language answers |
|---|---|---|---|
| Qwen3-4B | 11.7 | 2.05 [1.85, 2.26] | reliable; 15–30% cut off at 1,024 tokens |
| Navarasa-2.0 (Gemma-7B + Indic data) | 5.1 | 1.40 [1.26, 1.55] | reliable |
| Gemma 4 E4B | 3.0 | 1.12 [1.04, 1.21] | reliable, best quality |
| Sarvam-1 (base) | 2.5 | 1.03 [0.88, 1.21] | 36% of translations untranslated |
| Lumma-0.6B (FrontiersMind) | 2.3 | 1.46 (transformers, 10 items) | 60% of translations untranslated |

Sources: [`crossmodel_tokens.csv`](results/tables/crossmodel_tokens.csv),
[`crossmodel_summary.csv`](results/tables/crossmodel_summary.csv),
[`crossmodel_topup.csv`](results/tables/crossmodel_topup.csv) (40 items per language) · claims C60–C63, C72
</details>

## Why it happens

The results above come down to how the tokenizer cuts up Indian scripts. These measurements need no GPU; they
read the tokenizer and the drafters' checkpoints directly.

### 1 · The token tax

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/token-tax-dark.svg">
  <img alt="Bar chart: tokens needed vs English for the same content. Hindi 4.46×, Tamil 6.18×, Kannada 6.95×, Telugu 7.02×, Malayalam 7.31×" src="docs/assets/token-tax-light.svg" width="100%">
</picture>

<details><summary>Table view</summary>

| | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| Tokens vs English (95% CI) | 1.00 | 4.46 [4.38, 4.54] | 6.18 [6.06, 6.30] | 7.02 [6.88, 7.15] | 6.95 [6.81, 7.09] | 7.31 [7.17, 7.46] |
| Tokens per word | 1.26 | 4.78 | 10.14 | 11.41 | 11.85 | 13.43 |

Source: [`results/tables/token_tax.csv`](results/tables/token_tax.csv) · status `MEASURED` (claim C22)
</details>

Side finding: **Qwen3 ships exactly the Qwen2.5 tokenizer** (same vocabulary and all 151,387 merges; four new special
tokens), so published Qwen2.5 token-tax figures carry over, and these numbers independently reproduce them.

### 2 · Most Dravidian tokens are fragments of a character

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fragmentation-dark.svg">
  <img alt="Stacked bar chart: share of tokens that are character fragments. English 0%, Hindi 52%, Tamil 64%, Kannada 71%, Malayalam 74%, Telugu 81%" src="docs/assets/fragmentation-light.svg" width="100%">
</picture>

Qwen3's 151k-token vocabulary has only **14 whole Telugu characters** (Tamil 28, Kannada 25, Malayalam 32) and **no**
multi-character Dravidian tokens, so most letters are emitted as partial UTF-8 sequences, exactly like the
`E0 B1` + `86` pairs in the banner above. Source: [`fragmentation_ref.csv`](results/tables/fragmentation_ref.csv).

### 3 · Pruned-vocabulary drafters hit a hard ceiling

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ceiling-dark.svg">
  <img alt="Grouped bar chart: best possible acceptance length with 7 draft tokens. English EAGLE-3 head reaches 6.05 on English but only 1.46 to 1.66 on Dravidian languages; a full-vocabulary drafter could reach about 7.9 everywhere" src="docs/assets/ceiling-light.svg" width="100%">
</picture>

EAGLE-3 heads draft over a pruned 32k vocabulary. Reading the id maps straight from the checkpoints, both public
Qwen3-8B heads can propose **almost none of the tokens that start a Dravidian character** (0% for the English head, at most 12.6% for the Hindi/Gujarati head). Even a perfect drafter is then
capped at **1.46–1.75 tokens per step on Dravidian text, and drafting more tokens does not help**: every character
boundary cuts the run. Rebuilding the vocabulary for Hindi fixes Hindi (100% coverage) but does not transfer.

<details><summary>Table view</summary>

| Ceiling, tokens per step | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| English EAGLE-3 head, 3 draft tokens | 3.51 | 2.89 | 1.46 | 1.63 | 1.53 | 1.66 |
| English EAGLE-3 head, 7 draft tokens | 6.05 | 4.09 | 1.46 | 1.64 | 1.53 | 1.66 |
| Hindi/Gujarati EAGLE-3 head, 7 draft tokens | 6.52 | 7.87 | 1.63 | 1.75 | 1.61 | 1.75 |
| Any full-vocabulary drafter, 7 draft tokens | 7.55 | 7.88 | 7.91 | 7.92 | 7.92 | 7.93 |

Upper bound on reference text, not engine measurements · source: [`oracle_tau_bound.csv`](results/tables/oracle_tau_bound.csv) (claim C39)
</details>

### 4 · Baselines verified before any comparison

Each drafter was checked on English prompts before any comparison, to confirm it was set up correctly
(acceptance length τ, tokens per step):

| English configuration check | This repo, τ | Published |
|---|---|---|
| DFlash on Qwen3-8B, vLLM 0.34 | **5.51** | 4.9× average speed-up (a different measure; H200, authors' setup) |
| DFlash on Qwen3-8B, SGLang 0.5.23 | **5.51** | same |
| Red Hat EAGLE-3 head, 3 draft tokens | **2.68** | τ 2.13–2.48 (model card) |


## Pilot runs (used to design the study, exploratory)

<details><summary>The small first runs that set the pre-registered thresholds</summary>


> [!IMPORTANT]
> Pilot split only: 12 parallel prompts per language × 3 repeats, used to set the
> [frozen pre-registration](docs/PREREG.md). These are **not** confirmatory results; the report-split runs
> (100 prompts × 3 repeats per cell, tuned draft lengths) decide them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pilot-speedup-dark.svg">
  <img alt="Pilot speed-up for one user. n-gram copier: English 1.46×, Dravidian 2.64–2.70×. DFlash: English 2.39×, Dravidian 1.05–1.57×. English EAGLE-3 head: English 2.11×, Dravidian 0.99–1.03×" src="docs/assets/pilot-speedup-light.svg" width="100%">
</picture>

- **The English EAGLE-3 head gives no speed-up on Dravidian text** (0.99–1.03×; acceptance 1.15–1.20), sitting
  under the coverage ceiling it was predicted to hit. The Hindi/Gujarati head reproduces its own model card
  (Hindi 2.01, English 1.49).
- **DFlash, the strongest full-vocabulary drafter, loses most of its benefit** (English 2.39×, Dravidian
  1.05–1.57×), so vocabulary coverage is not the whole story.
- **A model-free n-gram copier does best on Dravidian text** (2.64–2.70×, acceptance 2.6–2.9) and worst on English.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pilot-load-dark.svg">
  <img alt="DFlash speed-up under load. At 16 concurrent users English keeps 1.29×, while Hindi 0.96×, Tamil 0.85×, Telugu 0.75×, Kannada 0.73×, Malayalam 0.53× are slower than no speculation" src="docs/assets/pilot-load-light.svg" width="100%">
</picture>

Under load the gap widens: at 16 concurrent users **DFlash makes every Indic language slower than not
speculating** (Malayalam 0.53×) while English still gains 1.29×; the n-gram copier keeps 2.0–2.3× on Dravidian
text. Energy follows: with no speculation, 100 words of Malayalam cost ~10× the GPU energy of 100 English words
(2,495 J vs 260 J, one user); the n-gram copier cuts Dravidian energy per word by 55–60%.

<details><summary>Table view (pilot, Qwen3-4B unless noted)</summary>

| Speed-up vs no speculation | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram, 1 user | 1.46 | 2.14 | 2.67 | 2.70 | 2.70 | 2.64 |
| n-gram, 16 users | 1.24 | 1.61 | 2.30 | 2.19 | 2.07 | 2.03 |
| DFlash, 1 user | 2.39 | 1.80 | 1.57 | 1.49 | 1.34 | 1.05 |
| DFlash, 4 users | 1.97 | 1.76 | 1.34 | 1.29 | 1.17 | 0.95 |
| DFlash, 16 users | 1.29 | 0.96 | 0.85 | 0.75 | 0.73 | 0.53 |
| English EAGLE-3 (8B), 1 user | 2.11 | 1.20 | 0.99 | 1.03 | 1.02 | 1.00 |
| Hindi/Gujarati EAGLE-3 (8B), 1 user | 1.26 | 1.65 | 0.95 | 1.09 | 1.01 | 0.93 |
| DFlash (8B), 1 user | 2.22 | 1.84 | 1.32 | 1.11 | 1.27 | 0.96 |

Sources: [`pilot_vllm_4b_noise.csv`](results/tables/pilot_vllm_4b_noise.csv),
[`pilot_vllm_8b_noise.csv`](results/tables/pilot_vllm_8b_noise.csv) (paired bootstrap CIs per cell);
raw logs under [`results/raw/pilot_vllm_4b`](results/raw/pilot_vllm_4b) and
[`results/raw/pilot_vllm_8b`](results/raw/pilot_vllm_8b).
</details>
</details>

## Engineering

```mermaid
flowchart LR
  D[Frozen benchmark<br/>6 languages × 4 tasks<br/>sha256 manifest] --> S
  C[YAML sweep config] --> S[Sweep runner<br/>one launch per arm<br/>block-randomised cells]
  S --> G{VRAM guard<br/>pre-flight + in-run}
  G --> E[vLLM 0.34 · SGLang 0.5.23<br/>WSL2 · sm_120]
  S --> L[Async load generator<br/>closed-loop + Poisson<br/>pre-tokenised prompts]
  L --> E
  E -->|per-request spec metrics<br/>+ output token ids| R[(results/raw<br/>append-only JSONL<br/>+ run manifests)]
  T[NVML energy<br/>1 Hz telemetry] --> R
  R --> A[Analysis<br/>bootstrap CIs · Holm<br/>per-position acceptance]
  A --> F[Tables & figures<br/>make figures]
```

| | |
|---|---|
| **Per-request acceptance on both engines** | vLLM `metrics.speculative_decoding` and SGLang `sglext.spec_tokens_details`, so acceptance is per language, not pooled. Engines define "acceptance length" differently (SGLang's own figure read 5.72 where its raw counters give 5.51), so every τ is recomputed as `(accepted + steps) / steps`. |
| **Engine-truth mechanism analysis** | vLLM's per-step accept counts + streamed token ids reconstruct which token each rejection happened on (alignment verified against token counts), answering *"did the drafter fail on a token outside its vocabulary?"* from the production engine, not a re-implementation. |
| **No OOM, no silent spill** | On WSL the driver can spill VRAM into system RAM and silently corrupt timing. A guard refuses launches that do not fit in free VRAM and invalidates runs that touch the ceiling. It caught SGLang at 24.1 / 24.5 GB. |
| **Fair comparisons** | Same pre-tokenised prompts, `max_num_seqs` and memory policy for every arm including the baseline; repeats in seeded shuffled order so laptop thermal drift cannot align with one arm; GPU energy per cell from the NVML counter. |
| **Reproducible & auditable** | Pinned model, drafter and dataset revisions; checksummed benchmark (`make data`); engine lockfiles; a run manifest per launch; [claim ledger](docs/CLAIMS.md); thresholds [pre-registered](docs/PREREG.md) before confirmatory runs. |

<details><summary><b>Bring-up notes from this GPU</b> (what broke and why)</summary>

- **Qwen3-8B + an EAGLE-3 head left 0.35 GiB of KV cache** on 24 GB with default `max_num_seqs`. Capping it at the
  design's maximum concurrency (32), for every arm, fixed it.
- **SGLang's `--mem-fraction-static` covers weights + KV only**; CUDA graphs and activations come on top, so it
  needs far more headroom than vLLM's `gpu_memory_utilization`.
- **The public English EAGLE-3 head uses the *speculators* format with `norm_before_residual: true`**, which SGLang
  0.5.23 does not implement. Converting it would silently run a different network, so it is measured on vLLM only.
- **vLLM 0.34's v2 model runner needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1`** under WSL2; SGLang needs its venv on `PATH`
  to JIT-compile kernels with `ninja`.
- **`nvidia-smi` has no total-energy field on this driver, but NVML's counter works.** The GPU's power cap depends on
  the laptop's power mode (175 W in Turbo, 55 W in Silent). Every manifest records the enforced cap, and sweeps
  refuse to start below 140 W.

Full record: [`docs/ENGINE_STATUS.md`](docs/ENGINE_STATUS.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md)
</details>

## Engine × drafter status

On an NVIDIA RTX 5090 Laptop GPU (24 GB, `sm_120`), Qwen3 in bf16:

| Arm | Drafter | vLLM 0.34.0 | SGLang 0.5.23 |
|---|---|:---:|:---:|
| A0 | none (baseline), Qwen3-4B / 8B | ✅ ✅ | ✅ ✅ |
| A1 | engine n-gram | ✅ | ✅ |
| A3 | [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), English, pruned vocab | ✅ | ❌ [unsupported variant](docs/ENGINE_STATUS.md) |
| A4 | [`SwitchXDDD/multilingual-eagle3-qwen3-8b`](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b), Hindi/Gujarati, pruned vocab | ✅ | ✅ |
| A5 | [`z-lab/Qwen3-{4B,8B}-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16), full vocab | ✅ ✅ | ✅ ✅ |
| A7 | tuned copier: suffix decoding + adaptive verification (Triton attention) | ✅ | ❌ fixed draft count |
| A9, A10 | byte-completion fallback on the tuned copier (our plug-in) | ✅ | ✅ external-corpus variant |
| A11 | our Indian-language EAGLE-3 head for Qwen3-4B (H-ind) | ✅ | not yet tested |
| A12 | our hybrid: tuned copier or H-ind per request (plug-in) | ✅ | ❌ needs a vLLM plug-in API |

## Quickstart

```bash
git clone https://github.com/pratx1906/indicspec && cd indicspec
uv sync --extra analysis --extra data
make test           # CPU unit + property tests (what CI runs)
make data           # rebuild IndicSpec-Bench from pinned sources, verify sha256
make figures        # regenerate the charts above from results/tables

# GPU, inside Linux or WSL2
bash env/install_engines.sh all                   # vLLM and SGLang in separate venvs
bash scripts/smoke.sh vllm A5 qwen3-8b            # one arm, six languages
bash scripts/sweep.sh configs/pilot_vllm_4b.yaml  # a full sweep (resumable)
```

## Repository layout

```text
indicspec/
├── src/indicspec/
│   ├── tokens/      byte-level BPE decoding · token classes · EAGLE-3 draft-vocab maps · safetensors reader
│   ├── harness/     server launcher · VRAM guard · load generator · sweep runner · telemetry · equality checks
│   ├── analysis/    token tax · coverage · oracle ceiling · per-position acceptance · pilot noise ·
│   │                tuning · confirmatory tests · figures
│   ├── drafters/    our vLLM plug-ins (script-aware copier, byte-completion, hybrid) · training-set builder
│   │                and audit for the Indian draft head
│   ├── fastserve.py one-command tuner: measures every safe setting on your GPU, picks the fastest
│   └── data/        IndicSpec-Bench builders (FLORES via IndicGenBench · XQuAD-IN · Belebele · Aya)
├── configs/         pinned models, arms, engines, data sources, sweep configs
├── schemas/         JSON Schemas for request logs and run manifests
├── results/         raw/ append-only logs · tables/ generated
├── docs/            brief · plan · pre-registration · claim ledger · decisions · engine status · assets/
├── tests/           unit · property · data (pytest markers: gpu, slow, data)
├── env/             engine install script and lockfiles
└── scripts/         smoke, sweep, probe and figure runners
```

## Roadmap

- [x] Scaffold, CI, environment probe, claim ledger
- [x] IndicSpec-Bench: 6 languages × 4 tasks, parallel items, pilot / tuning / report splits, checksummed
- [x] Token tax, fragmentation, draft-vocab coverage, oracle ceiling
- [x] Engine bring-up on `sm_120`, smoke matrix, English configuration checks (Gate G0 passed)
- [x] Pilot sweeps (pilot split) → [pre-registration frozen](docs/PREREG.md) before any confirmatory run
- [x] Draft-length tuning per drafter on the tuning split ([D-020](docs/DECISIONS.md))
- [x] Greedy-equality gate: failures traced to bf16 near-tie flips (the plain model shows them too under a
      different batch shape); rule amended before any confirmatory data ([D-021](docs/DECISIONS.md))
- [x] Confirmatory sweep, Qwen3-4B (vLLM): H2, H3, H4, G1, G2 ([verdicts](results/tables/confirm_vllm_4b_verdicts.json))
- [x] Confirmatory sweep, Qwen3-8B (vLLM): H1 confirmed; final verdicts over both models ([D-027](docs/DECISIONS.md))
- [x] Exploratory sampled-decoding and long-answer runs ([D-026](docs/DECISIONS.md))
- [x] Exploratory thinking-mode study, sequential to convergence ([D-028](docs/DECISIONS.md))
- [x] Cross-engine check on SGLang (DFlash acceptance, n-gram) ([C57](docs/CLAIMS.md))
- [x] Exploratory cross-model test: 17 open models, tokenizers, n-gram gain, answer quality ([D-025](docs/DECISIONS.md))
- [ ] SGLang confirmatory sweeps (secondary engine) · Poisson arrivals
- [x] Class-level acceptance from engine traces (H3, G2) and load crossover per language (H4)
- [ ] Coverage-split acceptance for the EAGLE-3 heads · Nsight-backed cost model
- [ ] Sampling-distribution correctness suite for every reported arm
- [x] Byte-completion fallback drafter and `fastserve` tuner ([D-033, D-034](docs/DECISIONS.md))
- [x] Trained Indian-language EAGLE-3 head for Qwen3-4B and copier + head hybrid, tuning split ([D-035](docs/DECISIONS.md))
- [ ] D-035 pre-set test on report items · English-only control head (A13) · then Qwen3-8B and SGLang

## Related work

Closest prior work: phrase-level speculative decoding with Telugu/Kannada/Hindi results on Qwen3-4B
([arXiv 2611.12464](https://arxiv.org/abs/2611.12464)); dictionary n-gram drafting for high-fertility scripts
([DictSpec, UNLP 2026](https://aclanthology.org/2026.unlp-1.15/)); a Hindi/Gujarati EAGLE-3 head
([SwitchXDDD](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b)); SPEED-Bench
([arXiv 2604.09557](https://arxiv.org/abs/2604.09557)); DFlash ([arXiv 2602.06036](https://arxiv.org/abs/2602.06036)).
IndicSpec evaluates the drafters people deploy, in production engines under load, on all four Dravidian languages
with parallel content, and explains the results at the byte level. Search log: [`docs/NOVELTY_LOG.md`](docs/NOVELTY_LOG.md).

## Limitations

- **Hardware:** one consumer laptop GPU (RTX 5090 Laptop, 24 GB, capped at 175 W) under WSL2, so absolute speeds
  will differ on data-centre GPUs. Ratios between drafters and languages are the main result, and it is not yet
  tested whether they transfer.
- **Models:** the confirmatory tests cover one model family (Qwen3, 4B and 8B). The cross-model test of 17 open
  models is exploratory: 10–20 items per language, raised to 40 with confidence intervals for the four models
  that answer reliably. Two FrontiersMind models ran in transformers because vLLM does not support them.
- **Engines and load:** vLLM is the primary engine. SGLang is only a cross-check, not a confirmatory sweep. Load is
  closed-loop (each user sends a new request when the last one finishes); Poisson arrivals are not yet tested.
- **Decoding:** the confirmatory runs use greedy decoding (temperature 0), thinking mode off and at most 256 new
  tokens per answer. At 256 tokens a Dravidian answer holds roughly a tenth as many words as an English one.
  Exploratory checks on Qwen3-4B cover the other settings: sampling leaves one-user results unchanged (the
  copier's lead shrinks ~18% at 8 users), 1,024-token answers raise the gains and keep the gap (C68–C69), and
  thinking mode changes the picture because the reasoning is in English (C70–C71; those runs also use
  sampling and longer answers, so the size of the thinking effect is not isolated). The brief's
  sampling-distribution test passes for the n-gram copier and DFlash on Qwen3-4B in float32; the 8B bf16 run
  is invalid because plain decoding did not match itself ([D-029](docs/DECISIONS.md), C73).
- **"Lossless" up to bf16 rounding:** speculative outputs can differ from plain decoding where the top two tokens are
  nearly tied. The plain model differs from itself the same way under a different batch shape
  ([Amendment 2](docs/PREREG.md#amendment-2-2026-11-26-after-the-correctness-gate-before-any-confirmatory-report-split-sweep)).
- **Answer quality:** not measured in the confirmatory tests. The cross-model quality check uses automatic proxies
  (gold answer present, chrF, correct script), not human judgement.
- **Ceilings on reference text:** the coverage and oracle ceilings in finding 3 are computed on reference text, not
  on model outputs, so they are upper bounds.
- **Energy:** GPU board energy only (NVML), not the whole system.
- **Benchmark:** four tasks, about 100 report prompts per language. The chat prompts are machine-translated, carry
  translationese risk, and still need native-speaker review.

## Licence and citation

Code is released under the [Apache License 2.0](LICENSE). Benchmark sources keep their own licences
(CC-BY-SA-4.0, Apache-2.0); this repo ships builders and checksums, not their text. Cite via
[`CITATION.cff`](CITATION.cff).
