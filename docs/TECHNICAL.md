# IndicSpec: technical summary

For readers who work on inference systems and speculative decoding. Everything here is implemented in this
repository; every number cites a row of the [claim ledger](CLAIMS.md) and every design choice a
[decision record](DECISIONS.md). Pre-registered definitions are in [PREREG](PREREG.md).

## 1. Setting

- **Targets:** Qwen3-4B and Qwen3-8B (bf16), thinking off unless stated. Tokenizer: byte-level BPE, 151,643
  tokens, identical to Qwen2.5's (all 151,387 merges).
- **Engines:** vLLM 0.34.0 (v2 model runner), SGLang 0.5.23; one RTX 5090 Laptop GPU (24 GB, sm_120, 175 W cap)
  under WSL2.
- **Benchmark (IndicSpec-Bench):** parallel items in en, hi, ta, te, kn, ml; tasks: chat (Aya, machine-translated),
  extractive QA (XQuAD-IN), summarisation, translation (FLORES-IN). Pilot / tuning / report splits, SHA-256
  manifest. Confirmatory analysis reads only `split == "report"`.
- **Load:** closed-loop concurrency c ∈ {1, 2, 4, 8, 16, 32}; `max_num_seqs = 32` for every arm in the confirmatory sweeps (64 / 128 in the
  capacity runs, D-040 / D-041), baseline
  included; prompts pre-tokenised; greedy decoding, 256 new tokens (1,024 in a robustness run).

## 2. Definitions and estimators

- **Acceptance length** τ = (Σ accepted draft tokens + Σ verify steps) / Σ verify steps, from per-request engine
  counters (vLLM `metrics.speculative_decoding`, SGLang `spec_tokens_details`), recomputed identically on both
  engines because their own reported figures differ in definition.
- **Speed-up (confirmatory):** mean over items of per-request tokens/s with the drafter ÷ the same for no
  drafter (A0), paired by item, language and concurrency; 95% CI by paired bootstrap over items (10,000
  resamples). **Exploratory D-032 to D-035 comparisons:** geometric mean over prompts of per-token latency
  ratios, 2,000 bootstrap resamples. The two estimators are never mixed in one table.
- **Language ratio** R_L = mean τ_L / mean τ_en over parallel items. Multiplicity: Holm across the four Dravidian
  languages (family-wise α = 0.05).
- **Equality:** greedy outputs of every drafter are compared with plain decoding. Divergences are traced to bf16
  near-ties (top-2 logit gap below rounding); the plain model shows the same flips under a different batch
  shape. The exact pass rule is PREREG Amendment 2.
- **Step-cost model** (exploratory, C80): step time s = a + b·T + e·c·L with T verified tokens, c concurrent
  requests, L context length; fitted a = 10.2 ms, b = 0.14 ms/token, e = 0.41 ms per 1k-token context per request
  (median absolute error 8% in sample, 11% out of sample). It predicts why long drafts stop paying under load.

## 3. Mechanism: why Indian scripts break learned drafters

- **Token tax:** tokens per word en 1.26, hi 4.78, ta 10.14, te 11.41, kn 11.85, ml 13.43 (C22).
- **Fragmentation:** each Indic code point is 3 UTF-8 bytes; Qwen3's vocabulary holds only 14 whole Telugu
  characters (ta 28, kn 25, ml 32) and no multi-character Dravidian tokens, so 64–81% of Dravidian tokens are
  `BYTE_FRAGMENT_LEAD` / `BYTE_FRAGMENT_CONT` (partial UTF-8 sequences).
- **Pruned draft vocabularies:** EAGLE-3 heads draft over a 32k subset (`d2t` map). Read directly from the
  checkpoints, the public Qwen3-8B heads cover 0% (English head) and ≤ 12.6% (Hindi/Gujarati head) of the tokens
  that start a Dravidian character. An oracle drafter restricted to that vocabulary is capped at τ ≤ 1.46–1.75 on
  Dravidian reference text for any draft length, because every character boundary terminates the accepted run
  (C39). Measured: τ 1.10–1.25 (H1 confirmed, C64–C67).
- **Copying wins for the same reason:** fragment sequences of frequent characters recur, so an n-gram/suffix
  matcher accepts 67.5% of drafted Dravidian continuation-fragment positions, against 21.2% for all English
  positions (confirmatory, C55).

## 4. Systems built

### 4.1 Tuned copier (D-032, arm A7)
vLLM GPU suffix decoding (per-request suffix structure over prompt + output, `suffix_decoding_max_cached_requests:
0` so no cross-request memory), K = 24, with **adaptive verification**: per-slot acceptance confidences from an
online estimator decide how many draft tokens to verify given the batch, so drafting shrinks under load. Requires
`--attention-backend TRITON_ATTN` on sm_120. Dravidian speed-up vs the stock n-gram copier: ×1.37 [1.33, 1.41] at
c = 1, ×2.23 at c = 8, ×1.14 at c = 32 (Qwen3-4B); passes on Qwen3-8B and Gemma 4 E4B (C77–C79).

### 4.2 Byte-completion fallback (D-034, arms A9/A10)
When the copier has no match (85% of English steps, 48% of Dravidian steps), draft from a successor table built
from plain text that completes the current partial UTF-8 character and likely next characters; script-gated, with
smoothed confidences fed to adaptive verification. +4–7% at c = 1; fails the pre-set 1.10 bar (C81–C84).

### 4.3 fastserve (D-033)
`python -m indicspec.fastserve tune --model <path>` measures plain, n-gram, tuned copier and byte-completion on the
user's GPU and prompts at 1/8/32 users and selects the fastest configuration whose CI is never below plain
decoding at any load (C85).

### 4.4 Indian-language EAGLE-3 head, H-ind (D-035)
- **Data:** 92,400 prompts from licence-allow-listed sources (Aya Dataset, Aya Collection without Dolly-derived
  subsets, AI4Bharat IndicQA and IndicAlign, IndicGenBench XorQA-IN / XQuAD-IN train/dev / FLORES-IN dev,
  Wikipedia, UltraChat). **Leakage guard:** any 60-character NFC- and whitespace-normalised window shared with any
  benchmark row (any split) drops the candidate (18,082 dropped). Near-duplicates, wrong-script prompts and length
  outliers removed. **Answers:** Qwen3-4B greedy, thinking off, ≤ 1,024 tokens (self-distillation, so the head
  learns the target's own distribution). **Answer audit:** degenerate loops (< 30% distinct 8-grams over ≥ 200
  tokens) and wrong-language answers dropped (~6,200 Dravidian loops removed). Final: 44,796 conversations,
  50.7M tokens (ta/te/kn/ml 7,319–7,607 each, hi 3,000, en 12,000).
- **Model:** EAGLE-3 (vLLM Speculators 0.9.0): one Llama-style decoder layer (hidden 2,560, 32 heads, 8 KV heads)
  over fused target hidden states from layers 2, 18 and 33; draft vocabulary 32,000 chosen by token frequency on
  the training answers (99.7% token coverage); input embeddings frozen.
- **Training:** test-time-training unroll of 3 steps, KL loss to the target distribution, Muon + AdamW (AdamW peak
  lr 1e-3, warm-up and decay), sequences packed to 2,048 tokens, 90/10 train/validation split. Target hidden states generated
  online by a vLLM server on the same GPU (FP8 transfer, nothing stored: offline storage would need ~450 GB).
  One epoch, 24,689 steps, 3 h 20 min; stopped at the plateau (training accuracy flat from ~6k steps).
- **Held-out validation:** full-sequence acceptance 0.78 / 0.63 / 0.53 for draft positions 1 / 2 / 3
  (conditional 0.78 / 0.81 / 0.83). In vLLM: τ 4.3–4.5 on Dravidian tuning items (C86) and 4.15 on the pre-set
  report-item test (C89), vs 1.10–1.25 for the public heads.

### 4.5 Copier + head hybrid (D-035, arm A12)
A vLLM speculator plug-in ([`vllm_hybrid.py`](../src/indicspec/drafters/vllm_hybrid.py)), registered with
`register_speculative_method`, subclassing vLLM's EAGLE speculator and owning a suffix speculator:

```text
per engine step, for the batch:
  suffix.propose()                                   # cheap: GPU suffix match, K = 24
  use_suffix[i] = suffix.num_valid[i] >= 10          # match-length rule, per request
  if all(use_suffix):  skip the head entirely        # no head cost on all-copy steps
  else:                head.propose(steps = 5)       # CUDA-graph step count clamped to 5
  draft[i], conf[i] = suffix or head, per request
  adaptive verification sizes the verify step from conf and the batch
  each drafter's online statistics see only the outcomes of its own drafts
```

Two failure modes found on the tuning split, both now fixed:
1. vLLM captures the head's multi-step decode as one CUDA graph using the configured K, so it ran 24 head steps
   per iteration whatever step count was requested (27.7 vs 16.6 ms per step). Fixed by clamping the step count at
   the decode entry points so the captured graph has 5 steps.
2. Choosing by the suffix drafter's online confidence is self-reinforcing: its statistics only update when its
   draft is verified, so once the head is chosen the suffix's estimate freezes. Thresholds 0.3–2.5 all failed
   (0.89–1.00 of the copier). The match length is an exogenous signal and works.

Lossless for greedy and sampled decoding as long as drafts are proposed greedily; probabilistic draft sampling is
refused because the suffix drafter has no draft distribution.

## 5. Experimental protocol

- **Fairness:** identical pre-tokenised prompts, memory policy and `max_num_seqs` per arm; block-randomised cell
  order; for exploratory head-to-heads, ABBA arm order and a pre-cell cool-down to 78 °C (the laptop splits cells
  into fast and slow thermal regimes at 86–88 °C; same-arm repeats drift 3–15%).
- **Validity guards:** sweeps refuse to start below a 140 W enforced power cap; a VRAM guard refuses launches that
  do not fit and invalidates runs that approach the ceiling (WSL2 can silently spill into system RAM); every run
  writes a manifest (versions, revisions, power cap, temperatures).
- **Pre-registration:** hypotheses H1–H4 and gates G1–G3 with numeric thresholds frozen before the confirmatory
  data (commit 6023a78); amendments only before the data they govern. D-035's design, arms and pass rule were
  fixed before training; its final hybrid setting was fixed on the tuning split before any report item was run.
- **D-035 pass rule:** hybrid ÷ tuned copier on Dravidian ≥ 1.10 at c = 1 with CI above 1; CI not entirely
  below 1 at c = 8 and 32; English at c = 1 not more than 2% below the copier. Attribution: H-ind vs an
  English-only head trained on the same token count (A13), on Dravidian τ.

## 6. Results at a glance

| | Evidence | Dravidian τ | Dravidian speed-up, c = 1 / 8 |
|---|---|---|---|
| Public EAGLE-3 heads (8B) | confirmatory | 1.10–1.25 | 0.97–1.12 / 0.85–0.96 |
| DFlash (4B) | confirmatory | 1.46–2.09 | 1.11–1.56 / 0.76–1.00 |
| n-gram copier (4B) | confirmatory | 3.62–3.81 | 2.97–3.11 / 1.95–2.17 |
| Tuned copier (4B) | exploratory, report items reused | 5.61 | 3.40 / 2.58 |
| H-ind head (4B) | exploratory, report items reused | 4.15 | 2.91 / 2.32 |
| Hybrid (4B) | exploratory, fails its pass rule under load | 6.28 | 3.73 / 2.22 |

Pre-registered verdicts over both models: H1 confirmed, H2 and H3 inconclusive (n-gram confirmed, DFlash
falsified), H4 confirmed, G1 yes, G2 no.

## 7. Threats to validity

- One consumer GPU; ratios between drafters and languages are the result, absolute throughput is not.
- Thermal state of a laptop is a confounder; controlled by ABBA order and cool-down, not eliminated.
- Mostly closed-loop load; Poisson arrivals checked exploratorily (light load C108; saturating load D-043).
- Confirmatory evidence is Qwen3-only; Qwen3's tokenizer is unusually expensive for Dravidian scripts, and the
  copier's advantage largely disappears with Indian-friendly tokenizers (17-model test, C60–C63, C72).
- The head is trained on the target's greedy outputs, which loop in ~20% of Dravidian answers before the audit;
  benchmark outputs may still contain repetition that favours copying.
- Chat prompts are machine-translated; answer quality is measured by automatic proxies only.
