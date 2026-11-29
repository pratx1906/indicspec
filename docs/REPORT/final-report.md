# Speculative decoding on Indian languages: final report

*IndicSpec, 28 November 2026. Supersedes the [interim note](interim-qwen3-4b.md). Each number cites its row in
the [claim ledger](../CLAIMS.md) (Cnn). Confirmatory tests and their decision rules were frozen in advance in
[PREREG.md](../PREREG.md) (commit 6023a78, plus two dated amendments). Everything labelled exploratory was not
pre-registered.*

## Summary

Speculative decoding is the standard way to speed up LLM serving without changing the output (up to rare
numerical near-ties, Section 7). A cheap
*drafter* guesses several tokens, and the large model checks them all in one step. Published speed-ups are
measured almost entirely on English. We measured the drafters people actually deploy, in production engines
under real load, on Tamil, Telugu, Kannada, Malayalam, Hindi and English.

Main findings:

1. **The drafter ranking reverses with the language.** On Qwen3-4B the strongest learned drafter (DFlash) is
   best on English (2.26×) but falls to 1.11–1.56× on Dravidian languages. A model-free n-gram copier does the
   opposite: 1.40× on English and about 3× on every Dravidian language (C52).
2. **Pruned-vocabulary EAGLE-3 drafters do not work on Dravidian text at all.** On Qwen3-8B both public
   EAGLE-3 heads give 0.97–1.12× on Dravidian languages, because their vocabularies cannot express the tokens
   that start a Dravidian character (C64, C65, C39).
3. **Load makes it worse.** DFlash stops helping at 8 users on Telugu, Kannada and Malayalam but only at 32 on
   English (C54). On Qwen3-8B, DFlash gives Malayalam no gain even at one user (0.96×; a small effect, see
   Section 4) (C67).
4. **The cause is the tokenizer.** Qwen3 needs 4.5–7.3× more tokens than English for the same content, and
   64–81% of Dravidian tokens are fragments of one character (C19, C22). In an exploratory test, among the
   three other models that answer reliably, the n-gram copier's unusual Dravidian advantage falls as the
   tokenizer gets cheaper: 2.05 (Qwen3-4B), 1.40 (Navarasa), 1.12 (Gemma 4) (C60, C72).
5. **Thinking mode changes the picture** (exploratory). Qwen3 reasons in English even for Indian-language
   prompts, so about half of the output carries no token tax. With thinking on, the copier's Dravidian
   advantage falls by a third and DFlash gains 8–21% on Indian languages. These runs also differ in sampling
   and answer length from the reference run, so the size of the effect is not due to thinking alone
   (C70, C71).

## 1. Setup

| | |
|---|---|
| Hardware | One RTX 5090 Laptop GPU (24 GB, sm_120), locked to 175 W, WSL2 |
| Engines | vLLM 0.34.0 (primary), SGLang 0.5.23 (cross-check) |
| Models | Qwen3-4B and Qwen3-8B, bf16 |
| Drafters | n-gram copier (k=8), DFlash (full vocabulary, k=15), English EAGLE-3 head and Hindi/Gujarati EAGLE-3 head (pruned 32k vocabulary, k=3, 8B only). Draft lengths tuned on a separate split |
| Prompts | 100 held-out parallel prompts per language: QA, summarisation, chat, translation |
| Load | 1–32 concurrent users (4B), 1–8 (8B), closed loop |
| Decoding | Greedy, thinking off, up to 256 new tokens (exploratory runs vary each of these) |
| Measure | Speed-up: tokens per second relative to no speculation, ratio of per-prompt means, paired by prompt; 95% bootstrap CIs over prompts; Holm correction across the pre-registered tests |
| Acceptance length τ | Tokens produced per verification step, (accepted + steps) / steps, computed per request and averaged over prompts. Pooling all requests first gives lower values (e.g. n-gram Tamil 2.78 instead of 3.71), so compare τ only within one table |

Before the report data was collected, each drafter was checked on English prompts to confirm it was set up
correctly (C40, C41). DFlash reached τ = 5.51 on Qwen3-8B on both engines; its authors report a 4.9× average
speed-up on H200 GPUs, a different measure, so this shows the drafter works rather than matching their number.
The English EAGLE-3 head reached τ = 2.68 against 2.13–2.48 on its model card. Outputs were also checked
against plain decoding (Section 7).

## 2. Qwen3-4B (confirmatory)

![Speed-up at one user, Qwen3-4B](../assets/confirm-speedup-light.svg)

| Speed-up at 1 user (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram copier, k=8 | 1.40 [1.31, 1.48] | 2.31 [2.14, 2.47] | 3.11 [2.85, 3.36] | 3.00 [2.75, 3.25] | 3.11 [2.85, 3.38] | 2.97 [2.73, 3.21] |
| DFlash, k=15 | 2.26 [2.11, 2.42] | 1.82 [1.74, 1.91] | 1.56 [1.49, 1.62] | 1.50 [1.46, 1.54] | 1.30 [1.26, 1.34] | 1.11 [1.09, 1.13] |

32,400 requests, no cells excluded (C52). DFlash keeps only 0.46–0.66 of its English acceptance length on
Dravidian languages. The copier's acceptance is about 2.5× its English value (C53). A Dravidian answer repeats
long runs of the prompt's tokens, which is exactly what a copier predicts.

![DFlash under load](../assets/confirm-load-light.svg)

Speculation spends spare GPU capacity, and with more users there is less to spare. DFlash becomes a net loss at
8 users on Telugu, Kannada and Malayalam, 16 on Tamil and 32 on English (C54; the crossover is the smallest load
whose one-sided Bonferroni-corrected upper bound is below 1, per Amendment 1). The copier still helps every
Dravidian language at 32 users (1.19–1.52×) but slows English from 8 users.

Exploratory breakdowns of the same logs (C56, C59):

- **Task:** the copier's Dravidian gain is 3.8–4.1× on QA and summarisation, 2.2–2.4× on chat and 1.3–1.6× on
  translation, where the answer cannot copy the prompt.
- **Energy:** at 16 users DFlash spends 1.4–1.9× the GPU energy per Dravidian word; the copier saves 16–28%.
  Without speculation, 100 Malayalam words cost 2,502 J against 274 J for English.

## 3. Qwen3-8B (confirmatory)

![Speed-up at one user, Qwen3-8B](../assets/confirm-8b-speedup-light.svg)

| Speed-up at 1 user (95% CI) | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| English EAGLE-3 head, k=3 | 1.95 [1.90, 2.00] | 1.18 [1.16, 1.19] | 1.00 [0.99, 1.01] | 1.03 [1.02, 1.04] | 1.02 [1.01, 1.03] | 0.97 [0.96, 0.98] |
| Hindi/Gujarati EAGLE-3 head, k=3 | 1.34 [1.31, 1.37] | 1.75 [1.73, 1.78] | 0.99 [0.98, 1.00] | 1.12 [1.11, 1.13] | 1.07 [1.06, 1.08] | 0.97 [0.96, 0.97] |
| DFlash, k=15 | 2.28 [2.15, 2.42] | 1.70 [1.65, 1.76] | 1.29 [1.26, 1.32] | 1.13 [1.11, 1.15] | 1.24 [1.21, 1.26] | 0.96 [0.95, 0.97] |

288 cells; 7 baseline cells were excluded by the pre-registered VRAM rule, each keeping at least 2 of 3
repeats (C64). Both EAGLE-3 heads accept only 1.10–1.25 tokens per step on Dravidian text, below the
pre-registered collapse threshold of 1.5 (C65). That is under the ceiling computed from their vocabularies
alone (Section 5). Each head helps mainly the language it was trained for (the Hindi/Gujarati head also gives
English 1.34×) and gives Dravidian languages essentially nothing; at 8 users both make every Dravidian
language slower (0.85–0.96×). DFlash repeats its 4B pattern (C66, C67).

## 4. Verdicts against the pre-registration

Hypotheses as worded in [PREREG](../PREREG.md) §3, with the computed verdicts:

| | Pre-registered hypothesis (scope) | Verdict | In plain words |
|---|---|---|---|
| H1 | Pruned-vocabulary EAGLE-3 heads collapse on Dravidian text (A3, A4 on 8B) | **Confirmed** | Both heads accept 1.10–1.25 tokens per step on Dravidian text |
| H2 | Full-vocabulary drafters do not collapse (A5 on 4B and 8B, A1 on 4B) | **Inconclusive**: confirmed for n-gram, falsified for DFlash on both sizes | The copier keeps (and exceeds) its English acceptance; DFlash keeps only 40–66% of it |
| H3 | Byte-fragment tokens are predictable (A1, A5 on 4B) | **Inconclusive**: confirmed for n-gram, falsified for DFlash | The copier accepts fragment-continuation tokens far more often than English tokens; DFlash much less often |
| H4 | The load at which speculation stops paying differs by language (A1, A5 on 4B) | **Confirmed** | DFlash stops paying much earlier on Dravidian languages; the copier much later |
| G1 | Is there a real language gap? | **Yes** | |
| G2 | Is the gap explained by the token-class mix? | **No** under the strict joint rule | See below |

Two notes on these verdicts:

- **H4 scope correction.** The first published combined verdict for H4 was "inconclusive" because the
  analysis code also counted the 8B DFlash pair, which the pre-registration does not cover. Restricted to the
  pre-registered scope, H4 is confirmed (D-030). The 8B DFlash crossovers are reported as an extra check: en
  above 8 users, ta 8, te 4, kn 8, ml 1.
- **Precision.** The CIs cover variation between prompts, not between server launches. Repeated baselines on
  8B moved 2–3% between sessions, so effects within about 5% of 1.0 (the 8B EAGLE-3 heads on Dravidian text,
  DFlash on Malayalam at one user) should be read as "no gain" rather than as a measured slowdown.
- **G2.** Re-weighting Dravidian positions to the English token-class mix is not informative here: English
  positions are 97% Latin letters and punctuation, which make up only 3–4% of Dravidian positions, so the two
  mixes barely overlap.

"Inconclusive" for H2 and H3 does not mean weak data: the two drafters move clearly in opposite directions,
and the pre-registered rule asked for one answer covering both.

## 5. Why: the tokenizer

- **Token tax.** For the same content Qwen3 needs 4.46× (Hindi), 6.18× (Tamil), 6.95× (Kannada), 7.02×
  (Telugu) and 7.31× (Malayalam) as many tokens as English (C22). Qwen3 uses exactly the Qwen2.5 tokenizer.
- **Fragments.** Qwen3's 151k vocabulary has 14 whole Telugu characters and no multi-character Dravidian
  tokens, so 64–81% of Dravidian tokens are partial UTF-8 sequences (C19). Part of this is structural:
  GPT-2-style pre-tokenizers split abugida words at every vowel sign, so BPE can never merge across them
  (Regmi et al., arXiv 2608.26449).
- **Ceiling for pruned drafters.** Reading the id maps from the checkpoints, the two EAGLE-3 heads can
  propose almost none of the tokens that start a Dravidian character (0% for the English head; at most 12.6%,
  Tamil, for the Hindi/Gujarati head; C35). Even a perfect drafter is then capped at 1.46–1.75
  tokens per step, and drafting more tokens does not help, because every character boundary ends the run
  (C39). A full-vocabulary drafter's ceiling is about 7.9 in every language.

These explain both directions. A copier thrives on long, predictable fragment sequences. A pruned drafter is
blocked at every character. A full-vocabulary learned drafter can propose the tokens but predicts them poorly,
accepting only 15% of whole-character tokens in Malayalam (C56).

## 6. Exploratory checks

**Sampled decoding** (C68; 50 items, temperature 0.7, top-p 0.8, top-k 20). Every speed-up at one user stays
within 4% of its greedy value. At 8 users the copier's Dravidian advantage over English shrinks to 0.82
[0.79, 0.86] of its greedy size.

**Longer answers** (C69; up to 1,024 tokens). The copier reaches 3.7–4.4× on Dravidian text (English 1.47×);
DFlash 2.58× on English and 1.18× on Malayalam. The gap stays.

**Thinking mode** (C70, C71; 40 items per language, run in two stages until the estimates stopped moving).
Only 5–7% of the reasoning is in the prompt's script, and reasoning is about half of every Indian-language
output. The copier's Dravidian speed-up falls from about 3.0× to 2.0×; DFlash gains on every Indian language
(Malayalam 1.11× → 1.34×). The copier's Dravidian/English contrast shrinks to 0.65 [0.59, 0.72] of its
thinking-off size, while DFlash's grows to 1.29 [1.19, 1.40] times its thinking-off size. Caveat: the
thinking runs use sampling (temperature 0.6) and up to 2,048 tokens, while the thinking-off reference is greedy
with 256 tokens. Longer answers alone raise gains (above), so these sizes mix thinking with length and
sampling; the per-segment acceptance (high on the Indian-language answer, low on the English reasoning) is the
cleaner evidence for the mechanism.

**Cross-engine** (C57, C58). On SGLang 0.5.23 DFlash's acceptance matches vLLM's within 0.04 in every language.
SGLang's n-gram drafter keeps a server-wide memory of earlier requests; without flushing it, a repeated-prompt
benchmark read 3.8× on English instead of 0.97×.

**Cross-model** (C60–C63, C72; 17 models ran, including Qwen3-4B and Qwen3-0.6B). Tokens per Dravidian word
range from 2.3 (FrontiersMind Lumma) and 2.5 (Sarvam-1) through 3.0 (Gemma 4) and 11.7 (Qwen3) to 15.7
(OpenHathi). With 40 items per language, the copier's Dravidian/English gain is 2.05 [1.85, 2.26] on Qwen3-4B,
1.40 [1.26, 1.55] on Navarasa and 1.12 [1.04, 1.21] on Gemma 4, the three models that answer reliably; Sarvam-1,
a base model, gives 1.03 [0.88, 1.21]. The trend is not monotone across every model: Lumma (2.3 tokens per word)
shows 1.46 and OpenHathi (15.7) 1.97, both from 10 items. Cheap tokens do not guarantee good answers: Lumma
left 60% of Indian-language translations in English (C63).

**Convergence audit** (D-028). Every language contrast in the confirmatory and exploratory runs has a CI that
excludes 1. Many single cells, especially n-gram cells, do not reach ±5% precision, because the copier's gain
varies a lot between items.

## 7. Correctness

**Greedy equality.** Every drafter's greedy output diverged from plain decoding on 36–48% of prompts, and so did
the plain model itself with 16 requests in flight (47–48 of 120). All 241 divergences picked the model's 2nd-
or 3rd-ranked token at a near-tie. This is consistent with bf16 rounding in batched computation rather than a
drafter bug. The near-tie rule was amended before report data existed (Amendment 2, C49–C51); its threshold
was set at the largest gap observed, which Amendment 2 discloses.

**Sampling distribution** (D-029, C73). The brief asks whether drafters leave the *sampled* output
distribution unchanged (temperature 0.7, top_p 0.8, top_k 20). For 24 prompts (4 per language), 800 samples
of the first 8 tokens were drawn per arm and per prompt, and the joint distribution of the first 3 tokens was
compared with plain decoding (permutation chi-square, Holm over prompts). A second plain run (A0b) is the
control: if plain decoding does not match itself, the test cannot judge a drafter.

| Run | Control (A0b) | n-gram | EAGLE-3 | pruned EAGLE-3 | DFlash |
|---|---|---|---|---|---|
| Qwen3-4B, float32 | pass (TV ≤ 0.04) | **pass** (0/24, TV ≤ 0.04) | – | – | **pass** (0/24, TV ≤ 0.05) |
| Qwen3-8B, bf16, no prefix cache | **fail** (1/24) → run invalid | – | 2/24 rejected | 4/24 | 3/24 |

In float32, where rounding noise is negligible, neither the n-gram copier nor DFlash changes the sampled
distribution at this test's resolution. The 8B run cannot be judged: plain bf16 decoding differed between two
launches. Its drafter differences (TV up to 0.16) sit almost entirely on two prompts, one of which also
drifted in the control. A first run with bf16 and prefix caching was invalid for the same reason (D-029).

**Rejection sampler, without model numerics** (D-031 P0, C75). vLLM's own rejection-sampling function was fed
known target and draft distributions, 2,000,000 requests per case. The emitted tokens follow the target
distribution (all goodness-of-fit tests pass, TV ≤ 0.004) for both the copy-style path (n-gram, suffix) and the
draft-model path (EAGLE-3, DFlash). Together with the float32 result above, this is the evidence that speculative
sampling in this engine is lossless (top-k/top-p masking, applied earlier, is not covered); the 8B bf16 differences are attributed to rounding, not proven to be.

## Follow-up fix experiments (exploratory, D-031)

Three fixes from the cited plan (`docs/research/fix-plan.md`) were tested, each with its pass rule written
before its data.

- **Smarter copier** (P1). Replaying the copier on logged answers showed that matching on whole words or longer
  windows adds at most 5%, so no new copier was built. Drafting more tokens per step (16 or 24 instead of 8),
  or vLLM's built-in `suffix` drafter, makes Dravidian generation 21–26% faster than today's copier at one user
  but 31–39% slower at 32 users (C74). No setting is better everywhere; the useful lesson is that draft length
  should depend on load.
- **Indian-tokenizer drafter** (P2, the owner's idea). A one-day test asked how often a small drafter guesses
  Qwen3-4B's next word. Gemma 4 E4B: 33% Tamil, 17–22% Telugu, Kannada and Malayalam (23% overall, twice
  Qwen3-0.6B's 10%); Sarvam-1 (a base model) about 2% (C76). The pre-set bar was 25%, so the drafter was not
  built. Making it work would need distilling the drafter onto Qwen's outputs.
- **EAGLE-3 vocabulary patch** (P3) was not started.

### A fix that works: verify only the drafts worth verifying (D-032, C77–C80)

**Why the copier slows down under load.** vLLM's n-gram copier proposes a full block of drafts at every step,
filling the block with the last token when it finds no match, and all of them are verified. On tuning-split
replays 85% of English and 49% of Dravidian steps have no match, so most verified drafts are filler. At one user
that work is nearly free; at 32 users it competes with real tokens, which is why longer drafts lost in P1. A fitted
step-cost model (C80) reproduces this: each verified token costs about 0.14 ms on top of a 10 ms step, and it
predicts measured speed-ups to within about 10%.

**The fix.** vLLM 0.34 can verify only the globally most promising drafts, if the drafter reports a confidence for
each one (adaptive verification, which on this laptop GPU needs the Triton attention backend). Two drafters were
tested against today's copier (n-gram k8 on the default backend), each with the pass rule fixed in advance:
vLLM's built-in suffix drafter, which learns confidences online, and a **script-aware copier** built for this
project as a vLLM plug-in, whose confidences depend on the script of the text and the match length, calibrated
on tuning data only.

| Dravidian speed-up vs today's copier (95% CI) | 1 user | 8 users | 32 users | English, 1 user | Rule |
|---|---|---|---|---|---|
| Qwen3-4B, built-in suffix + adaptive | ×1.37 [1.33, 1.41] | ×2.23 | ×1.14 | ×1.10 | pass |
| Qwen3-4B, script-aware copier | ×1.33 [1.27, 1.39] | ×1.67 | ×1.13 | ×0.94 | fail (English) |
| Qwen3-8B, built-in suffix + adaptive | ×1.21 [1.18, 1.25] | ×1.36 | ×1.45 | ×1.00 | pass |
| Qwen3-8B, script-aware copier | ×1.10 [1.07, 1.13] | ×1.38 | ×1.42 | ×0.92 | fail |
| Gemma 4 E4B, built-in suffix + adaptive | ×1.13 [1.11, 1.14] | ×1.54 | ×2.03 | ×1.06 | pass |
| Gemma 4 E4B, script-aware copier | ×0.97 [0.95, 0.98] | ×1.29 | ×1.92 | ×0.92 | fail |

The built-in configuration passes on all three models and also speeds English up under load (×1.3–3.3 at 8–32
users). On Gemma 4, today's copier is slower than no speculation at 32 users; the fix turns that into a gain.
The script-aware copier removes the loss under load too, and on Qwen3-4B its script dimension adds 12% at 8 users
over a script-blind table, but it is weaker at one user. Part of the 8-user gain on Qwen3-4B is the Triton
backend itself (today's copier is ×1.27 faster there). Greedy outputs match plain decoding as often as today's
copier does. SGLang 0.5.23 verifies a fixed number of drafts per request, so the fix cannot be expressed there.
All of this is exploratory: 50 items per language, one repeat, greedy decoding, one GPU.

### A new drafter for split characters: byte completion (D-034, C81–C83)

**Idea.** Byte-level tokenizers (Qwen, Llama-3- and GPT-style) split most Indian-script characters into 2–3
fragment tokens, so the next token after a fragment is largely determined. When the built-in suffix drafter has
nothing to propose, a small table (the most frequent next token after the last two tokens, built from plain text
and the model's tokenizer only, no model outputs) proposes a short completion chain, with a confidence per token
for adaptive verification. It runs as a vLLM plug-in with a small GPU kernel, on top of the suffix drafter.

**What happened.** Offline, against the old n-gram copier, it raised tokens per step by 34% (Dravidian and Hindi).
Against the current best (built-in suffix + adaptive verification) the pass rule, fixed in advance, asked for 10%
more speed on Dravidian at one user without losses under load. The first version (B1) gained 4–5% at one user on
Qwen3-4B and Qwen3-8B and lost up to 48% on English at 32 users. An instrumented run explained why:

- The fallback works in the engine as predicted (0.72 accepted tokens per fallback step on Dravidian, 0.71 offline)
  and it reduces the draft tokens verified per step; but the suffix drafter already has a draft on about 85% of
  Dravidian steps, so the fallback can only help on the other 15%. That bounds the gain to a few per cent.
- Its English confidences were five times too high (predicted 42% acceptance, actual 8%), so the engine verified
  English chains that almost never paid off.
- Under load the laptop GPU runs each cell in a fast or a slow regime; the slow one coincides with thermal
  throttling at 86–88 °C. Arms measured one after the other were partly comparing a cooler GPU with a hotter one.

The redesign (B2) gates the fallback to Indian scripts and smooths the table, and was tested with alternating
(ABBA) block order and a cool-down to 78 °C before each cell. **B2 also fails the 10% bar**: Dravidian ×1.065
[1.044, 1.087] at one user, ×0.89 at 8 users (sensitive to one unusually fast reference cell) and ×0.98 at 32;
English is now within ±3% of the reference. The byte-completion idea is a real but small gain for Indian scripts
on top of the best existing drafter. A larger gain would need a better drafter for the 85% of steps the suffix
drafter already covers.

**SGLang** (C84). SGLang cannot verify a different number of drafts per request, so the same plain text was given
to its n-gram drafter as an external corpus. Dravidian gains 3%, 6% and 7% at 1, 8 and 32 users over SGLang's own
n-gram drafter; English loses up to 12%, because the corpus cannot be limited to Indian scripts there.

**fastserve** (D-033, C85). A tool in this repository measures plain decoding, the n-gram copier, the suffix drafter
with adaptive verification and the byte-completion drafter on the user's own GPU and prompts, and prints the
fastest setup that is never slower than plain decoding. On two models not used anywhere else (Qwen2.5-7B-Instruct
and Navarasa-2.0) it ran end to end, rejected the n-gram copier (slower than plain decoding at 32 users) and picked
the byte-completion drafter (×1.95–1.96 at one user, ×1.24–1.27 at 32). These are small, single-repeat checks.


## 8. Limitations

- One consumer GPU under WSL2; absolute speeds will differ on data-centre GPUs, and transfer of the ratios is
  untested.
- Confirmatory tests cover one model family (Qwen3). The cross-model test is exploratory.
- Closed-loop load only; no Poisson arrivals. SGLang is a cross-check, not a confirmatory sweep, and the
  English EAGLE-3 head could not run on SGLang 0.5.23 (unsupported variant).
- CIs cover prompt-to-prompt variation only, not launch-to-launch variation (Section 4).
- The cost model (C80) is fitted to engine step timings, not to Nsight kernel traces.
- The laptop GPU throttles at 86–88 °C, which splits cells under load into fast and slow regimes. Exploratory
  comparisons before D-034's B2 test ran their arms one after the other without temperature control; their
  8- and 32-user ratios carry this extra variation (B2 used ABBA order and a cool-down).
- Answer quality is not measured in the confirmatory tests; the cross-model quality check uses automatic proxies.
- Energy is GPU-board energy only.
- Chat prompts are machine-translated and have not had native-speaker review.

## 9. Practical guidance

- Measure a drafter per language and at your real load. An English number does not transfer.
- Check a drafter's vocabulary before deploying it. A pruned vocabulary that lacks a script's character-start
  tokens caps the speed-up near 1× however good the drafter is.
- In vLLM 0.34, use the built-in suffix drafter with adaptive verification (`method: suffix`,
  `enable_adaptive_verification: true`; on this laptop GPU with `--attention-backend TRITON_ATTN`). It beat the
  n-gram copier on three models at 1, 8 and 32 users, in every language tested (D-032).
- Do not run a draft model or copier with a fixed draft length under heavy load: unverified-draft cost grows
  with the number of users (C74, C80).
- `python -m indicspec.fastserve tune --model <path>` measures these options on your own GPU and prompts and
  prints the fastest lossless command (D-033).
- The bigger lever is the tokenizer: models with Indian-friendly tokenizers remove most of the token tax.

## Reproduce

Code, configs and raw logs are in this repository. `bash scripts/reproduce.sh` (WSL or Linux) regenerates the
confirmatory tables, including the combined 4B+8B verdicts, and the exploratory sampled, long, thinking,
convergence and cross-model tables from the raw logs, then diffs them against the committed copies.
`make figures` regenerates the charts.
