# Research plan after D-036: the token tax is a compute problem, not a drafting problem

Status: 2026-11-30, owner-approved direction (D-037). Replaces further drafter work.

## 1. Why the project looped

Every drafter we built or tested (public EAGLE-3 heads, DFlash, the copier, our trained Indian head, the
copier + head hybrid, text-level drafters) helps one user and loses or stalls with many. Each time we treated
the loss as an implementation problem. It is not: it follows from the cost of a decoding step, which our own
fitted model (C80) already showed.

## 2. First principles

On this GPU, Qwen3-4B, a decoding step costs (C80, fitted on 36 cells, median error 8%):

> step time ≈ 10.2 ms (read the weights once) + 0.14 ms × (tokens processed in the batch this step) + KV term

- **Scale (fitted, not measured):** at a/b ≈ 73 tokens per step (10.2 / 0.14) the per-token term equals the
  fixed term; well below it, checking extra drafted tokens is cheap, so speculative decoding cuts *time*, and
  Indian languages gain most (their tokens are predictable). The fit is linear and cannot show where the GPU
  actually turns compute-bound; on a data-centre GPU a/b is much larger.
- **Break-even (same model):** with c users, k drafted tokens per request and τ tokens accepted per step,
  speculation pays when τ > (a + b·c·(1+k)) / (a + b·c). On Qwen3-4B with k = 8 that is τ > ~1.8 at 8 users and
  τ > ~3.4 at 32 users: the bar rises with load, so speculation's gain shrinks under load.
- **Compute floor:** a lossless decoder must run every output token through the full model at least once (its
  KV entry is needed by every later token), so compute per output character is at least
  *(tokens per character) × (compute per token)*. This is a FLOP bound; it limits throughput only when the GPU is
  compute-bound (many users), not at low load.

**Consequence.** Speculative decoding refunds the token tax's *latency* at low load but not its *compute*
under multi-user load. With Qwen3, a Telugu user costs about 7× the GPU work of an English user (C22, C91)
whatever the drafter. The problem is real; speculation is the wrong lever for it at scale. The only lever
that cuts compute and KV memory at every load is **fewer tokens per word**: the tokenizer.

## 3. Results that support this (saved, committed)

| Evidence | What it shows | Claim |
|---|---|---|
| Pre-registered tests, Qwen3-4B/8B | Speed-ups shrink with load; DFlash slower than nothing at 8+ users on Dravidian | C52–C56, C64–C67 |
| Step-cost model | 10.2 ms fixed + 0.14 ms per token; predicts load crossovers (median error 8–11%) | C80 |
| Tuned copier (D-032) | Best lossless setup; still falls from 3.4× (1 user) to 1.8× (32 users) | C77–C79, C89 |
| Trained Indian head + hybrid (D-035) | Head learns Dravidian (τ 4.15 vs 1.1–1.25) but hybrid fails under load (0.86×, 0.80× of copier) | C86–C89 |
| Text-level drafting replay (D-036) | Off-the-shelf text drafters too slow/inaccurate; one-word oracle worth 11.5 target tokens | C90 |
| Tokenizer tax across 6 tokenizers | GPT-4 4.8–9.0×, Qwen3 4.5–7.3×, GPT-4o 1.6–2.0×, Sarvam-1 1.1–1.35× vs English | C91 |
| Small text drafter (D-036 stage 1) | Stopped by the owner at step ~5,400/11,238 (val loss 2.38) when the direction changed; not evaluated | log only |

## 4. Paper 1 (analysis): "Speculative decoding cannot pay the token tax at scale"

- **Claim:** for high-fertility tokenizers, speculative decoding recovers latency at low load but cannot recover
  compute; the recoverable share falls to zero as tokens per step pass the hardware's crossover.
- **Content:** the decomposition and the lossless compute floor; the crossover predicted per language and load
  from the step-cost model, checked against the pre-registered results (2 models, 2 engines), energy data,
  the 17-model tokenizer test, and every drafter we built as a test of the bound.
- **Novelty check (2026-11-30):** speculation fading at high batch is known in general ([Liu et al., arXiv 2601.11580](https://arxiv.org/abs/2601.11580),
  [SPEED-Bench](https://arxiv.org/html/2604.09557v1), [Hydra](https://arxiv.org/pdf/2402.05109), counterpoint
  [MagicDec](https://arxiv.org/html/2408.11049v5)); multilingual acceptance gaps are known
  ([Curse of Multilinguality](https://arxiv.org/html/2605.30580v2)); token-tax measurement is known
  ([arXiv 2611.13058](https://arxiv.org/html/2611.13058)). No work found connects tokenizer fertility,
  speculation and serving load, or states the lossless compute floor for non-English serving.
- **Remaining work:** one validation run of the predicted crossover (the 8B model or a second GPU if available);
  writing. 1–2 weeks.

## 5. Paper 2 (method): a behaviour-preserving tokenizer swap for a deployed model

- **Problem:** cut a deployed model's tokens per word for Indian languages without retraining it from scratch
  and without degrading its answers, measured under real serving load.
- **Method:**
  1. Add Indian-language word and syllable tokens to Qwen3's vocabulary (target: Telugu 11.4 → ~2.5 tokens
     per word), chosen by tokens saved on the model's own answers.
  2. Initialise each new embedding as the mean of its constituent tokens' embeddings (Qwen3-4B ties input and
     output embeddings).
  3. Train only the new embedding rows plus low-rank adapters, by self-distillation on Qwen3's own 92,400
     answers (D-035 set, leakage-guarded), so the model keeps behaving like itself.
  4. Measure quality against the original model and speed in vLLM at 1, 8 and 32 users; speculative decoding
     still stacks on top.
- **Prior art and gap:** [Zero-Shot Tokenizer Transfer](https://arxiv.org/pdf/2405.07883),
  [In-Place Tokenizer Expansion](https://arxiv.org/pdf/2607.15232) (modest speed gains, no serving-load
  results); [BrahmicTokenizer-131K](https://arxiv.org/pdf/2605.29379) (no model training); merge-based
  extension stalls at the pre-tokenizer ([arXiv 2610.33016](https://arxiv.org/pdf/2610.33016)). Gap: a
  behaviour-preserving swap evaluated under serving load, for the highest-tax languages.
- **Expected gain:** about 3–4× fewer forward passes for Dravidian text, so roughly 3× faster at 32 users,
  where the best lossless drafter gives ~1.8×.
- **Kill test (fixed before data, D-037):** see DECISIONS.md D-037.

## 6. Sources

[Liu et al., arXiv 2601.11580](https://arxiv.org/abs/2601.11580) · [arXiv 2605.30580](https://arxiv.org/html/2605.30580v2) ·
[MagicDec](https://arxiv.org/html/2408.11049v5) · [SPEED-Bench](https://arxiv.org/html/2604.09557v1) ·
[Hydra](https://arxiv.org/pdf/2402.05109) · [Recursive SD](https://arxiv.org/pdf/2402.14160) ·
[Polish cross-family SD](https://arxiv.org/pdf/2604.16368) · [ZeTT](https://arxiv.org/pdf/2405.07883) ·
[In-Place Tokenizer Expansion](https://arxiv.org/pdf/2607.15232) · [When Tokenizers Fail](https://arxiv.org/html/2608.27658) ·
[Nepali vocabulary extension](https://arxiv.org/pdf/2610.33016) · [BrahmicTokenizer-131K](https://arxiv.org/pdf/2605.29379) ·
[Phrase-Level SD](https://arxiv.org/pdf/2611.12464) · [Indic Token Tax 2026](https://arxiv.org/html/2611.13058)
