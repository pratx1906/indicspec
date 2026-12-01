# Program-committee panel review: "Speculation refunds latency, not compute: the token tax under multi-user LLM serving"

Draft reviewed: `docs/paper1/paper.md` (2026-12-01, ~7,600 words, 13 sections + author-notes appendix).
Evidence checked: `docs/CLAIMS.md` (C19-C115), `docs/DECISIONS.md` (D-020/021, D-035, D-038-D-044), `docs/PREREG.md`,
and the raw tables `results/tables/d041_capacity_pooled.json`, `d042_tokswap.json`, `d043_poisson.json`,
`d044_analysis.json`, plus spot checks of `results/raw/xfam_d044c_qwen3-4b` and `results/raw/tokswap_d042_qwen3-4b_r1`
cell logs. Reviewers worked independently; the meta-review reconciles them. No repository file other than this one
was written.

Venues: (a) MLSys / systems-for-ML workshop, (b) EMNLP Industry Track, (c) main track (MLSys or ACL/EMNLP main).

---

## Summary of the submission (agreed by all three reviewers)

The paper measures speculative decoding on five Indian languages and English with Qwen3-4B/8B in vLLM (SGLang as a
cross-check) on one RTX 5090 Laptop GPU. A pre-registered part shows that pruned-vocabulary EAGLE-3 heads collapse on
Dravidian text because their draft vocabulary lacks the tokens that start a Dravidian character, while a model-free
n-gram copier gets ~3x at one user, and that the load at which speculation stops paying differs by language. An
exploratory part builds four drafters (tuned copier, byte-completion, a trained Indic EAGLE-3 head + hybrid, a
governor); only the tuned copier survives multi-user load. A second exploratory arc compares Qwen3-4B with Gemma 4
E4B (2.43-2.95x Dravidian GPU words/s at 96 users), isolates the tokenizer with vocabulary-extended "same-weights"
models (tokens/s 0.96-1.01x of the original) and an English control, extends to seven models in four families
(rank correlation of words/s with 1/tokens-per-word 0.74-0.93), and ships a capacity calculator and proxy.
The slogan is "speculation refunds latency, not compute; under load the tokenizer sets capacity."

---

## Reviewer 1 (systems / MLSys perspective)

**Expertise:** LLM serving systems, vLLM internals, speculative decoding under batching. Confidence 4/5.

### Novelty and significance
- The confirmatory finding that pruned EAGLE-3 draft vocabularies cannot propose Dravidian lead bytes (C35, C39, C65)
  is crisp, mechanistic, checkable before any GPU run, and actionable (`speccheck`). This is the most original
  systems-relevant result in the paper and is currently buried in Section 4.2.
- The headline is, in its strong form, close to a tautology: words/s = tokens/s / (tokens per word). If per-token
  cost is roughly independent of the tokenizer (which a back-of-envelope FLOP count predicts: adding 24k rows to a
  2,560-wide LM head is ~1.5% of Qwen3-4B's parameters, ~1.4% for OpenHathi-7B), then a 4x fertility gap is a 4x
  words/s gap at every load. The same-weights tests (C109, C115) confirm the back-of-envelope number; they do not
  reveal anything that needed a GPU to learn. The prediction recorded in D-042 ("about 1.0") shows the authors
  knew this.
- The genuinely non-obvious part is narrower: (i) at one user a high-fertility model *plus the right drafter* beats a
  low-fertility model (C99: Gemma plain / Qwen best 0.60-0.85x), and the order reverses under load (1.89-2.56x at
  the "32-user" point); (ii) drafters that raise acceptance (H-ind τ 4.15, hybrid τ 6.28) lose to the cheapest one
  under load, partly through a *standing* cost of carrying a head in the engine (C102). These are the results a
  serving audience would remember. The paper should be built around them, not around the slogan.

### Soundness
1. **The slogan is contradicted by the paper's own capacity data.** In `d041_capacity_pooled.json`, at 96 users
   (the highest load measured) Qwen3-4B + tuned copier serves 1.37-1.71x the GPU words/s of Qwen3-4B plain: te 221
   vs 140, ta 246 vs 159, kn 206 vs 141, ml 179 vs 118, hi 407 vs 296, en 1,083 vs 791. Speculation is still
   *adding capacity* at the top of the measured range. "Speculation refunds latency, not compute" is a statement
   about FLOPs per output token; capacity is throughput, and on this GPU at 96 users a 4B model is evidently not
   in the compute-bound regime where the Section 2.4 floor binds. The paper never shows a regime where the floor
   binds. What the data support is weaker and still useful: "under load, speculation's throughput gain shrinks to
   well below the tokenizer gap (1.4-1.7x vs ~4x)."
2. **Step-cost model.** A linear fit with a/b ≈ 73 tokens (C80) is a laptop-specific scale; its 8B refit has 20%
   holdout error and rank correlation 0.78 (C96), and C90 records that it over-projected the copier at 8 users
   (3.81 predicted vs 2.88 measured, +32%). Section 8.2 uses this model to project text-level drafters to
   0.45-1.11x without carrying that error. The break-even formula ignores draft cost (C111 says so) and the context
   term, which matters precisely for high-fertility languages (more tokens = longer contexts).
3. **Gemma 4 E4B is not "Qwen3-4B with a better tokenizer".** E-series Gemma models use per-layer embeddings and
   interleaved local (sliding-window) / global attention, so KV-cache size and attention cost per token under many
   concurrent long contexts are structurally lower than Qwen3-4B's full attention. That advantage grows with load and
   context length, i.e. exactly where the paper attributes the gap to the tokenizer. The English control (C110)
   assumes a language-independent, multiplicative model-efficiency factor; an attention-architecture advantage that
   scales with context *in tokens* interacts with fertility and violates that assumption.
4. **Seven-model test (C114).** One pass, no CIs, n = 7 with three Qwen models sharing the same tokens-per-word value
   (ties). Spearman ρ = 0.74 with n = 7 is not significant at 0.05 (p ≈ 0.06). The two Llama-2 models have full
   multi-head attention: in 24 GB a 7B MHA model cannot hold 64 sequences of ~1k tokens of KV, so their "64-user"
   numbers are KV-capacity-bound, not compute-bound, which drags the 7B models down and manufactures part of the
   "size does not matter, tokenizer does" pattern. Words/s here is computed, not measured: tokens/s on EOS-ignored
   512-token outputs divided by FLORES tokens per word.
5. **Unexplained per-language tokens/s differences.** In `d044_analysis.json` the *same* model at fixed 512-token
   outputs runs English markedly slower than Indian languages under load: Qwen3-4B 2,242 vs 3,148-3,179 tok/s at 64
   users; Qwen3-8B 936 vs 1,496-1,549; OpenHathi 487 vs 864-915 at 32 users. Cell order is shuffled, so this is not
   simply warm-up. Meanwhile D-042 measured the same Qwen3-4B, same output length, at 64 users as en 2,441 / te 1,798
   tok/s (the opposite ordering; prompts uncapped there, capped at 800 Qwen tokens in D-044). Same model, same
   nominal setting, Telugu tok/s differs 1.76x between two experiments. Prompt length (prefill, itself taxed) is a
   first-order driver of "tokens/s" and is not reported or controlled. Both the English control and the
   Table 7 conversion assume tokens/s is language-invariant; the data say it is not.
6. **Load model.** Closed-loop with 16 prompts for 1-8 user cells; the D-038 "32-user" cells never exceeded 29 in
   flight (disclosed). Poisson runs cover en/te only, one pass, 125 requests per cell (the design fixed 192; the
   deviation is in CLAIMS C113 but the paper calls the design "fixed before data" without noting it).

### Experimental design: missing baselines
- No data-centre GPU (A100/H100/L40S). The authors concede (Section 9) that a/b will be much larger there, which moves
  every break-even curve and every crossover. For an MLSys audience this single omission decides whether the result
  generalises. Even one rented H100 day replicating C106 and C109 would change my score.
- No larger targets (14B-32B, or an MoE such as Qwen3-30B-A3B): larger models stay memory-bound longer, which favours
  speculation under load and could reverse the qualitative story.
- No quantization (AWQ/FP8 weights, FP8 KV cache), which changes the memory/compute balance the argument rests on.
- Prefix caching and chunked-prefill settings are not reported per run; prefill of 4-7x longer Indic prompts is part
  of the tax and is not separated from decode.
- Other speculation methods: Medusa, lookahead decoding, EAGLE-3 with a full draft vocabulary, SuffixDecoding as
  published, and vLLM's heterogeneous-vocabulary / cross-tokenizer drafting (the paper's own Section 8.2 idea, which
  vLLM now supports) are not run in-engine.
- Only vLLM is tested under load for the capacity story; SGLang appears only as a one-user cross-check; no
  TensorRT-LLM.

### Presentation
Two papers in one: (1) a pre-registered drafter study, (2) an exploratory tokenizer-capacity study, plus a tool paper
(IndicRoute, fastserve, speccheck, taxcheck) and a negative-results section. The (Cnn) ledger citations are a good
internal discipline but unreadable for reviewers; Appendix A (author notes) and placeholder figures must go.

### Scores
| Venue | Score (1-5) | Confidence | Decision |
|---|---|---|---|
| (a) MLSys workshop | 4 | 4 | Accept (if cut to the drafter-collapse + load-crossover + standing-cost story) |
| (b) EMNLP Industry | 3 | 3 | Borderline (laptop GPU is weak "industry" evidence) |
| (c) Main track | 2 | 4 | Reject |

**Changes most likely to flip a reject:** (1) replicate C106/C109/C114 on one data-centre GPU and one larger model;
(2) restate the thesis to match the 96-user data (copier still +37-71% capacity) and show a regime where the
compute floor actually binds; (3) control or report prompt length/prefill and explain the per-language tokens/s
anomaly.

---

## Reviewer 2 (methodology / statistics perspective)

**Expertise:** experimental design, pre-registration, benchmarking statistics. Confidence 4/5.

### Positive
- Exemplary research hygiene for a single-author project: frozen pre-registration with dated amendments made before
  the governed data (PREREG Amendments 1-2), pass rules fixed before data for every exploratory drafter (D-035,
  D-039, D-042, D-044), negative results reported, an audit that superseded a flawed comparison (C95 -> C97 -> C99),
  item-reuse disclosed, thermal drift quantified rather than hidden (C98).
- The equality analysis (C50, C51: plain decoding diverges from itself under batch-shape changes) is a useful
  methodological contribution for anyone claiming "lossless" speculation in bf16.

### Soundness and statistics
1. **What is confirmatory vs what is headlined.** The pre-registration covers H1-H4 and G1-G3 on Qwen3 only. The
   title, abstract thesis and conclusion rest entirely on exploratory evidence (C99-C115). The abstract does say
   "pre-registered tests ... and exploratory follow-ups", but a reader will take the title as the tested claim.
   **PREREG gate G3 (fix value) is never reported** in the paper, although the tuned copier vs the n-gram copier
   (C77, 1.37 [1.33, 1.41]) looks like a G3 comparison; if it was not evaluated on fresh report items, say so.
2. **Garden of forking paths in the exploratory arc.** Four built drafters, many tuning variants (C86-C88 gates,
   thresholds 0.3-2.5), and report items reused across D-032/D-034/D-035/C95. Pass rules were fixed before data,
   which helps, but the *selection of which exploratory result becomes the headline* (capacity ratio at 96 users,
   "the robust headline", Section 7.1) was made after seeing that the calculator numbers were unstable (C107).
3. **Uncertainty is missing exactly where the headline lives.** Table 8 (2.43-2.95x) has no CI; the pass-to-pass
   agreement shows 10 of 84 cells differ by >15% and a range of 0.59-1.18 (C106). Table 7 and all ρ values are one
   pass with no interval; n = 7 Spearman with ties. The variance split (C114) ignores covariance and, as the paper
   admits, the fastest model also has the best tokenizer; with n = 7 that decomposition is close to meaningless.
4. **The tokenizer effect in C114 is not load-specific.** In `d044_analysis.json` the rank correlation with
   1/tokens-per-word is already 0.85-0.89 at **one user** (hi 0.852, ta 0.852, te 0.889) and *declines* for Telugu
   under load (0.889 -> 0.815 -> 0.741). The tokenizer share of variance is **highest at one user** (0.74-0.86) and
   **lowest at 64 users** (0.53-0.67). That is the opposite of "under load, the tokenizer sets capacity". It is what
   the arithmetic identity predicts at every load; what changes with load is speculation, not the tokenizer.
5. **Section 6.3 misreads its own decomposition.** After dividing by the English ratio, the language part is
   2.63-3.45x, *smaller* than the tokens-per-word ratio 3.48-4.31x (Table 6). If the tokenizer were the whole story
   the two rows would match; here the tokenizer *over*-predicts the language-specific gap, i.e. Gemma's per-token
   advantage is smaller on Indian text (implied te tokens/s ratio 4.65/4.06 = 1.15) than on English (1.35/1.02 =
   1.32). The paper's sentence "The remainder is not attributable to the tokenizer ... the tokenizer explains most
   of the gap, not all of it" implies a positive unexplained remainder; the residual is below 1. The honest
   statement is "tokens per word accounts for all of the language-specific gap and more; Gemma's per-token edge
   shrinks on Indian text (longer contexts? different answers?)". Also the two rows use different units: words/s
   from whitespace words in model *answers* (capacity curves) vs tokens per word on FLORES *references*. C95's
   answer-based ratios (Qwen te 10.98 vs Gemma 2.96, 3.71x) differ from FLORES (4.06x).
6. **Content is not held equal in the capacity comparisons.** Closed-loop words/s compares different answers:
   Qwen3-4B's Dravidian answers hit the 1,024-token cap 9-21% of the time and have chrF 25-32 vs Gemma's 58-63
   (C99, C100); C92 shows loops are common in Qwen-family Indic output. Looping, repetitive text is exactly what a
   copier accelerates, so Qwen+copier's τ (5.61, C89) and capacity may be inflated by degenerate output, while
   capped answers are truncated. Words/s of a worse answer is not the same product.
7. **"Same weights" is not quite same weights.** The D-037 swap trained new rows and rank-16 adapters (C92); the
   OpenHathi swap is untrained and generates meaningless text (C115). Both measure step cost with EOS ignored,
   which is fine, but the words/s "gains" (2.90-2.95x, 2.21-2.26x) are arithmetic on a tokens-per-word ratio from a
   model that cannot produce usable text. Moreover the two gains use different tokens-per-word sources (C92: word
   encoder on answers; C115: HF tokenizer on FLORES), which C115's own caveat notes but the paper does not.
8. **Thermal and single-pass.** Same-arm drift up to 1.90x at 32 users (C98) means 8/32-user ratios from one or two
   repeats on this laptop carry far wider uncertainty than bootstrap-over-prompts CIs report. The paper says so for
   C89; it should say so for C101, C102 (one repeat pair, per-repeat spread 0.39-1.41) and C114 (one pass).
9. **Sample sizes.** Quality evidence is 18 QA items per language and an in-house sentence-level chrF (C100); the
   pre-registered 100 x 3 design is not used anywhere after Section 5.1.

### Presentation
Good: limitations section is candid. Bad: the abstract and conclusion are more confident than Sections 6.3 and 9.
"With that caveat, the tokenizer explains most..." should be in the abstract too, together with "one laptop GPU".

### Scores
| Venue | Score (1-5) | Confidence | Decision |
|---|---|---|---|
| (a) MLSys workshop | 3 | 4 | Weak accept |
| (b) EMNLP Industry | 2 | 4 | Weak reject |
| (c) Main track | 2 | 4 | Reject |

**Changes most likely to flip a reject:** (1) fix the C114/C110 interpretation (not load-specific; Section 6.3
sign) and lead with what *is* load-dependent; (2) report CIs/repeat ranges for every headline ratio (Table 8,
Table 7) with ≥3 passes and randomized model order; (3) equalise content (fixed-length or quality-matched outputs)
for the capacity comparison and report G3.

---

## Reviewer 3 (NLP / multilingual / industry perspective)

**Expertise:** multilingual NLP, Indic tokenization, production deployment. Confidence 3/5.

### Novelty and significance
- The token tax itself is well known (Petrov et al. 2023, "Language Model Tokenizers Introduce Unfairness Between
  Languages"; Ahia et al. 2023, "Do All Languages Cost the Same?"; Rust et al. 2021 on tokenizer quality). These
  are **not cited**; they already argue that cost and latency scale with tokens per word. The paper must position
  itself against them: its delta is the *serving* evidence (load, engines, drafters), not the cost argument.
- Also missing or under-cited: SuffixDecoding (Oliaro et al.), the published basis of the "tuned copier"; prompt
  lookup decoding; Medusa; EAGLE-1/2/3; lookahead decoding; PagedAttention/vLLM and SGLang; "Synergy of speculative
  decoding and batching" / BASS-style batched speculation. Only four numbered references exist; most related work is
  inline links to arXiv IDs, several of which reviewers cannot verify.
- For industry readers the takeaways are strong and practical: do not deploy English EAGLE-3 heads for Dravidian
  traffic; use suffix + adaptive verification; pick models by capacity curves, not single-user speed; flush SGLang's
  n-gram cache when benchmarking (C58). The Poisson result (C113: Qwen+copier first-token p90 4-7 s vs Gemma
  ≤0.22 s on Telugu at 8-12 req/s) is the most persuasive production number in the paper.

### Soundness from an NLP angle
1. **Quality and language fidelity are under-measured** for a paper whose recommendation is "switch models". chrF
   with one reference and an in-house implementation, 18 QA items, chat answers unscored, machine-translated chat
   prompts. Sarvam-1, the top of Table 7, is a base model that ignores the chat format and leaves 36% of
   translations untranslated (C63, C76); listing it as the most capable server of Telugu words is misleading for
   practitioners unless quality is shown next to throughput.
2. **Whitespace words** are a poor unit across Dravidian agglutinative languages and Hindi (acknowledged, C47). The
   cross-language comparisons (e.g. "about the same English words per second") are fine within a language, but
   any statement mixing languages should use characters or a semantic unit (e.g. FLORES sentence equivalents).
3. **Thinking mode** (C70, C71): Qwen3 reasons in English even for Indic prompts, which halves the Dravidian token
   tax on half the output. For production reasoning models this is the realistic setting and it weakens both the
   copier story and the tax magnitude; it is one bullet in 4.4.
4. **Vocabulary-retrofit negative result** (Section 8.3) is honestly scoped ("our three short recipes") but adds
   little and invites the question "why not a model that was trained with an extended vocabulary?" Tamil-LLaMA in
   C114 is exactly that and is the cleanest within-model evidence (596 Tamil vs 126 Telugu words/s at similar
   tokens/s); it deserves to replace the untrained swaps as the centrepiece of the tokenizer argument.

### Experimental design (industry lens)
- One consumer laptop GPU under WSL2 is not a production environment; an Industry Track expects at least one
  realistic deployment (data-centre GPU, real or replayed traffic trace, cost per million words in dollars).
- The calculator's own outputs swing 58 -> 239 GPUs between passes (C107). Shipping a sizing tool with that
  sensitivity needs either more passes or a confidence band derived from repeated runs, which the paper partly does.
- The proxy test pointed both backends at one server (C105); "routing adds 1-4%" is a calculator number, not a
  live two-model measurement.

### Presentation
Far too long for any target venue (EMNLP Industry: 6 pages; workshop: 4-6; ACL main: 8). Sections 5.5, 8 and most
of 4.4 could go to an appendix or a companion report. The title promises a general law; the evidence is Qwen-vs-
Gemma on a laptop.

### Scores
| Venue | Score (1-5) | Confidence | Decision |
|---|---|---|---|
| (a) MLSys workshop | 3 | 3 | Weak accept |
| (b) EMNLP Industry | 3 | 3 | Borderline (accept only if shortened and run on realistic hardware) |
| (c) Main track | 2 | 3 | Reject |

**Changes most likely to flip a reject:** (1) cite and position against Petrov 2023 / Ahia 2023 / SuffixDecoding;
(2) show quality next to throughput for every model in the capacity tables (drop or flag Sarvam-1 base);
(3) one realistic deployment experiment (data-centre GPU, a traffic trace, cost per million words).

---

## Number check against CLAIMS (all reviewers)

Most numbers match their ledger rows exactly (Tables 1-5, 8-10, C22, C35, C39, C53-C56, C59, C64-C69, C72, C74,
C77-C83, C88-C90, C99-C115 spot-checked; Table 8 ratios recomputed from `d041_capacity_pooled.json`: te 652/221 =
2.95, ta 611/246 = 2.48, kn 501/206 = 2.43, ml 504/179 = 2.81, hi 1,062/407 = 2.61, en 1,111/1,083 = 1.03).
Discrepancies and dropped caveats:

| Where | Issue | Ledger |
|---|---|---|
| Abstract | "accepts 4.15 tokens per step": τ = (accepted + steps)/steps includes the target's own token; accepted draft tokens per step are ~3.15. Say "produces 4.15 tokens per verify step (τ)". | C89, §2.1 |
| §1, §6 intro | "Without any drafter ... 2.43-2.95x": the kn 2.43 uses Gemma + copier (501); Gemma plain gives 498/206 = 2.42. Trivial, but "without any drafter" should read 2.42-2.95x or say "best setting". | C106 |
| §6.3 | Interpretation: language part 2.63-3.45x < tokens-per-word ratio 3.48-4.31x, so the residual is below 1; "explains most, not all" misstates the sign. Units mixed (answer words vs FLORES tokens/word). | C110 |
| §6.2 | "Same weights": the D-037 swap has trained new rows + rank-16 adapters. Words/s gains for the two swaps use different tokens-per-word sources (answers vs FLORES); caveat in C115 not carried. | C92, C115 |
| §6.4 | "ρ 0.74-0.93 at every load" is correct but omits that the same ρ holds at one user and the tokenizer variance share falls with load (0.74-0.86 at 1 user -> 0.53-0.67 at 64). English ρ is 0.09-0.17 (not reported). | C114, d044_analysis.json |
| §7.4 | D-043 design fixed 192 requests per cell; 125 were run (pool size). CLAIMS notes it; the paper does not. | C113, D-043 |
| §8.2 | Projection drops the C90 caveat that the cost model over-projected the copier (3.81 vs measured 2.88). | C90 |
| §5.4 | τ 4.15 (H-ind on Qwen3-4B) is compared with 1.10-1.25 (public heads on Qwen3-8B, k = 3): different targets and draft lengths. | C65, C89 |
| §5.5 | C102's per-repeat spread 0.39-1.41 is not mentioned; "one repeat pair, heat-sensitive at 8 users" is. | C102 |
| Not in CLAIMS | Qwen3-4B total GPU words/s (needed to read Table 8) and the copier's +37-71% capacity gain at 96 users exist only in `d041_capacity_pooled.json` (Appendix A already lists the former). | C106 |
| Not in paper | PREREG gate G3 result. | PREREG §4 |

No number in the paper contradicts its cited row; the problems are interpretation, dropped caveats and one
mislabel (τ as "accepts").

---

## Meta-review

**Consensus.** All three reviewers value the research hygiene (frozen pre-registration, pass rules before data,
negative results, self-audit) and the crisp mechanistic result on pruned draft vocabularies. All three reject for a
main track. The disagreement is only about the workshop (3-4) and the Industry Track (2-3).

**Top weaknesses, ranked by likelihood of causing rejection.**
1. **The thesis outruns the data.** At 96 users the copier still raises Qwen3-4B's GPU words/s by 1.37-1.71x, so
   "refunds latency, not compute" is not shown for capacity; no compute-bound regime is demonstrated; and the
   cross-model tokenizer correlation is as strong at one user as under load (C114), so "under load the tokenizer
   sets capacity" is the arithmetic identity, not a load effect.
2. **Single consumer laptop GPU, small models, one engine under load.** The break-even scale a/b is laptop-specific
   and the authors expect it to be much larger on data-centre GPUs; no H100/A100, no >8B or MoE target, no
   quantization. Generality is the first question any systems PC will ask.
3. **Confounded model comparison and weak statistics for the headline.** Gemma 4 E4B differs in attention/KV
   architecture (local/global, per-layer embeddings) as well as tokenizer; the English control's sign is misread
   (Section 6.3); Table 7 is one pass, n = 7 with ties, MHA models KV-bound at 64 users; Table 8 has no CIs; an
   unexplained 1.4-1.9x per-language tokens/s difference within the same model (and 1.76x between D-042 and D-044
   for the same Qwen3-4B Telugu setting) undercuts the "tokens/s is fixed" premise.
4. **Content not held equal.** Qwen's Dravidian answers are lower quality, more often capped and loop-prone; copier
   gains and words/s are measured on different, partly degenerate outputs; quality evidence is 18 QA items and an
   in-house chrF.
5. **Scope, length and positioning.** ~7,600 words, two papers plus four tools; key prior work on the token tax
   (Petrov 2023, Ahia 2023) and on the copier (SuffixDecoding) uncited; PREREG G3 unreported; ledger IDs, placeholder
   figures and author notes still in the text.

**Recommendation.** Reject for a main-track venue in its current form; weak accept for an MLSys/systems-for-ML
workshop conditional on a focused rewrite; borderline/weak reject for the EMNLP Industry Track unless one realistic
deployment experiment is added. The strongest paper hiding in this draft is a short, defensible systems story: (i)
pruned EAGLE-3 vocabularies cannot start a Dravidian character (pre-registered, mechanistic, with a pre-deployment
check); (ii) for high-fertility languages the best drafter flips with load, and drafters that raise acceptance lose
to a copier under load partly through a standing engine cost; (iii) under multi-user load a lower-fertility model
without a drafter out-serves a high-fertility model with its best drafter by ~2.4-3x on this hardware, with the
Poisson first-token result as the production illustration. The tokenizer-capacity identity should be stated as an
identity, with the same-weights test as a confirmation that per-token cost does not depend on vocabulary size, not
as a discovery; the slogan should be rewritten to match the 96-user data. One data-centre-GPU replication of the
capacity ratio and the same-weights test, CIs from repeated passes, and correct positioning against the token-tax
literature would move the workshop version to a clear accept and make an Industry Track submission competitive.

### Scores at a glance

| Venue | R1 | R2 | R3 | Panel decision |
|---|---|---|---|---|
| (a) MLSys / systems-for-ML workshop | 4 | 3 | 3 | Weak accept (after cutting to ~6 pages) |
| (b) EMNLP Industry Track | 3 | 2 | 3 | Borderline, leaning reject |
| (c) Main track (MLSys / ACL / EMNLP) | 2 | 2 | 2 | Reject |
