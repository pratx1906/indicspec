# Speculation refunds latency, not compute: the token tax under multi-user LLM serving

**Pratyush Dixit** (independent)

*Draft, 2026-12-01. Every number cites a row of the project's claim ledger (`docs/CLAIMS.md`) as (Cnn).
Results marked **confirmatory** were tested against rules frozen before the data (`docs/PREREG.md`); everything
else is **exploratory**.*

---

## Abstract

For the same content, Qwen3's tokenizer needs 4.46–7.31× the tokens of English for Hindi, Tamil, Telugu,
Kannada and Malayalam (C22). Answers in these languages are therefore slower and need more GPU work.
Speculative decoding is the usual remedy. We measure it on these five languages and English in vLLM and SGLang
on one 24 GB consumer GPU, with pre-registered tests on Qwen3-4B and Qwen3-8B and exploratory follow-ups. At
one user a model-free copier gives about 3× on Dravidian text while English-trained EAGLE-3 heads give
essentially nothing (C52, C64). A head we trained on the target's own Indian-language answers accepts 4.15
tokens per step, but alone or combined with the copier it is slower than the copier at 8 and 32 users (C89).
A fitted step-cost model explains why: speculation refunds latency, not compute. Under load, the tokenizer
sets capacity. At 96 users Gemma 4 E4B serves 2.43–2.95× the Dravidian words per second of Qwen3-4B with its
best drafter (C106). The same Qwen3-4B weights with an added Indian vocabulary run at the same tokens per
second, which would mean 2.9× the Telugu words per second if answer quality held (C109); an English control
attributes most of the cross-model gap to tokens per word (C110). The pattern holds beyond one model pair: a second
model family keeps its per-token speed with a 50% larger Indian vocabulary (C115), and across seven models from
four families Indian-language words/s rank with tokens per word (ρ 0.74–0.93), not with size (C114). We release a
capacity calculator and practical guidance.

---

## 1. Introduction

A large language model writes one token per forward pass. Any language that a tokenizer splits into more tokens
therefore pays more per word: in latency, because each user waits for more passes, and in GPU work, because each
pass has to be computed. For Qwen3, whose tokenizer is identical to Qwen2.5's (C34), the same FLORES-200
sentences need 4.46× the English token count in Hindi, 6.18× in Tamil, 7.02× in Telugu, 6.95× in Kannada and
7.31× in Malayalam (C22). Per word, Qwen3 spends 1.26 tokens on English, 4.78 on Hindi and 10.14–13.43 on the
four Dravidian languages (C22). The cause is fragmentation: Qwen3's 151k-entry vocabulary contains 14 whole
Telugu characters and no multi-character Dravidian token at all (C29), so 63.5–80.6% of the tokens in
Dravidian reference text are partial UTF-8 byte sequences, against 0.02% in English (C19). We call this cost the
*token tax*, following prior measurement work [1]. It is not specific to Qwen: GPT-4's cl100k tokenizer needs
4.80–9.01× English, GPT-4o's o200k 1.57–1.97×, and Gemma 4's 1.31–1.90× on the same sentences (C91).

The tax shows up directly in energy. Without speculation, Qwen3-4B at one user spends 274 J of GPU energy per
100 English output words and 2,502 J per 100 Malayalam words, while the energy per 1,000 tokens is almost the
same (2,001 vs 2,034 J) (C59). The extra cost comes from producing more tokens, not from more expensive ones.

The standard way to make decoding faster without changing the output is speculative decoding: a cheap drafter
proposes several tokens and the target verifies them in one pass. Indian-language text should be a good case for
it, since many of its tokens are fragments of a character whose remaining bytes are predictable. This paper asks
what speculative decoding can and cannot recover of the token tax when a GPU serves many users at once, which is
how models are served in production.

At one user, speculation recovers much of the latency, but only with the right drafter: a model-free n-gram
copier gives about 3× on Dravidian text, while drafters trained on English give 0.96–1.56× (C52, C64;
confirmatory). Under multi-user load every drafter's gain shrinks, and the drafters we built to close the
Dravidian gap lose to the copier once 8 or more users share the GPU (C89, C101). A fitted step-cost model (C80)
explains the pattern: speculation buys latency with spare compute, and under load there is none to spend. The
lever that works at every load is fewer tokens per word. Without any drafter, a model with a better tokenizer for
these languages serves 2.43–2.95× the Dravidian words per second per GPU of Qwen3-4B with its best drafter at 96
users (C106). Because that comparison changes the model too, we isolate the tokenizer with a same-weights
vocabulary extension (C109) and an English control (C110).

**Contributions.**

1. A pre-registered evaluation of public drafters (n-gram copier, DFlash, two EAGLE-3 heads) on five Indian
   languages and English in a production engine at 1–32 concurrent users, with a mechanism: pruned draft
   vocabularies cannot propose the tokens that begin a Dravidian character (C35, C39, C52–C67).
2. Four drafters built for the gap and tested against rules fixed before their data: a tuned copier, a
   byte-completion fallback, a trained Indian-language EAGLE-3 head with a copier/head hybrid, and a load-aware
   drafter governor (C77–C89, C101, C102). Only the tuned copier survives multi-user load.
3. The observation that speculation refunds the token tax's latency but not its compute, stated with a fitted
   step-cost model and tested against capacity curves of two models up to 96 users (C80, C96, C103, C106).
4. A same-weights tokenizer test and an English-control decomposition showing that the tokenizer explains most of
   the capacity difference (C109, C110).
5. A capacity calculator (IndicRoute) that turns measured curves into GPU counts for a language mix and a per-user
   speed target, with ranges that expose its sensitivity (C103–C107).

---

## 2. Background

### 2.1 Speculative decoding and acceptance length

A drafter proposes *k* tokens; the target scores all of them in one forward pass, keeps the longest prefix that
matches its own choice, and adds one token of its own. Under greedy decoding the output is unchanged; under
rejection sampling the output distribution is unchanged. The quantity that drives the gain is the acceptance
length τ, the number of tokens produced per verification step. We compute it as (accepted draft tokens + verify
steps) / verify steps from per-request engine counters, identically for both engines, because the engines' own
reported values differ in definition (C42).

We use three families of drafters. **Copiers** (n-gram prompt lookup, suffix decoding) draft by matching the most
recent tokens against earlier text of the same request and cost almost nothing. **Learned heads** (EAGLE-3) are
small networks that read the target's hidden states and draft over a *pruned* vocabulary, typically 32,000 of the
target's 151,936 tokens for Qwen3-8B heads (C26). **Block drafters** (DFlash) draft a block over the full
vocabulary, sharing the target's embedding and output layer (C9).

### 2.2 Adaptive verification

vLLM's suffix drafter can run with *adaptive verification*: per-slot acceptance confidences decide how many
drafted tokens are worth verifying given the current batch, so speculation shrinks when the GPU is busy. On our
GPU (sm_120) it requires vLLM's Triton attention backend (D-032). We call suffix decoding with adaptive
verification and a draft budget of 24 tokens the **tuned copier** (arm A7).

### 2.3 A step-cost model

We fitted a linear model of engine step time on the confirmatory Qwen3-4B cells (C80):

> s = a + b·T + e·c·L,

with T the tokens processed in the batch during the step, c the number of concurrent requests and L the context
length. On our GPU, a = 10.2 ms, b = 0.14 ms per token and e = 0.41 ms per 1,000 context tokens per request; the
median absolute error of predicted speed-ups is 8% in sample and 11% on a separate run of 90 cells (rank
correlation 0.96) (C80). On Qwen3-8B the refit gives 19.3 ms + 0.242 ms per token + 0.45 ms per 1,000 context
tokens per request, with a worse holdout error of 20% (rank correlation 0.78) (C96). These are engine timings,
not kernel traces, and they are specific to this laptop GPU.

The ratio a/b (about 73 tokens per step on Qwen3-4B, 80 on Qwen3-8B; C80, C96) is a *fitted scale*: the number of
batch tokens at which the per-token term equals the fixed term. It is not a measured point where the GPU turns
compute-bound, and the linear fit cannot locate one.

**Break-even.** Ignoring draft cost and the context term, a plain step with c users processes c tokens and
produces c tokens; a speculative step with k drafted tokens per request processes c·(1 + k) tokens and produces
c·τ. Speculation pays only when

> τ > (a + b·c·(1 + k)) / (a + b·c).

At one user the bar is close to 1 for any small k. With the Qwen3-4B fit and k = 8 it rises to about 1.8 at 8
users and about 3.4 at 32 users (C111, derived from C80). The bar rises with load because verifying
drafted tokens stops being nearly free once the batch is large. Adaptive verification lowers the effective k
under load, which lowers the bar; it cannot make verification free.

### 2.4 Why speculation cannot pay the tax at scale

A lossless decoder must run every output token through the full model at least once, since later tokens need its
key-value entry. Compute per output word is therefore at least (tokens per word) × (compute per token). This is a
floor on work, not on time: at low load the GPU is limited by reading weights, speculation fills idle compute,
and latency falls. Under heavy load the GPU is busy computing, the floor binds, and a language that needs 7× the
tokens needs at least 7× the work whatever the drafter. In short, speculation refunds the token tax's latency at
low load but not its compute under multi-user load. Sections 4–7 test this.

---

## 3. Setup

**Benchmark.** IndicSpec-Bench holds parallel items in English, Hindi, Tamil, Telugu, Kannada and Malayalam over
four tasks: chat (Aya prompts, machine-translated), extractive QA (XQuAD-IN), summarisation and translation
(FLORES-IN). The same item ids appear in every language. Items are split into pilot, tuning and report splits with
a SHA-256 manifest. The confirmatory analysis reads only report-split rows. Later exploratory tests used report
items as well; we call these *report items reused for exploratory tests*, and each later run that needed fresh
items took them from pool positions no earlier run had used (D-038, D-040).

**Hardware.** One NVIDIA RTX 5090 Laptop GPU (24,463 MiB, compute capability 12.0) under WSL2 (C23), run in its
175 W performance mode (C43). Sweeps refuse to start below a 140 W enforced power limit (D-018), and a VRAM guard
refuses launches that would spill into system memory (D-014). Laptop heat is a real confounder: cells split into
fast and slow thermal regimes at 86–88 °C (C82). Exploratory head-to-head runs therefore use ABBA arm order with a
cool-down to 78 °C before each cell (C83, C99).

**Engines and models.** vLLM 0.34.0 is the primary engine; SGLang 0.5.23 is a cross-check. Targets are Qwen3-4B
and Qwen3-8B in bf16 with thinking off (the two share a byte-identical tokenizer, C28), and Gemma 4 E4B in the
tokenizer comparisons.

**Load.** Closed-loop: c users each send a request, wait for the answer and send the next. The confirmatory
grid is 1–32 users on Qwen3-4B and 1–8 users on Qwen3-8B (PREREG §1); capacity curves extend to 96 users (C106).
Random (Poisson) arrivals are tested separately (Section 7.4).

**Measures.** Three estimators are used and never mixed in one table. (i) *Confirmatory speed-up*: mean over
items of per-request tokens/s with the drafter divided by the same without a drafter, paired by item, with a
paired bootstrap CI (PREREG §2). (ii) *Exploratory head-to-heads* (D-032 onwards): geometric mean over prompts of
per-token latency ratios, 2,000 bootstrap resamples (C88, C89). (iii) *Capacity*: per-user words/s and total GPU
words/s, where words are whitespace-separated (C103). Whitespace words are a crude unit for agglutinative
languages (C47), but they are the same unit across models and tokenizers, which is what the comparisons need.

**Pre-registration.** Hypotheses, thresholds and pass rules were frozen before the confirmatory data:
H1 (pruned EAGLE-3 heads collapse on Dravidian text), H2 (full-vocabulary drafters do not), H3 (byte-fragment
tokens are predictable), H4 (the load at which speculation stops paying differs by language), and gates G1 (is
there a language gap?) and G2 (is it explained by the token-class mix?). Each confirmatory cell has 100 parallel
items × 3 repeats (C52). Two amendments were made before the data they govern; the second replaced a near-tie
rule for output equality that was below one bf16 logit step (C49–C51).

**Equality.** Drafted outputs differ from plain decoding only after bf16 near-ties: at 241 of 241 divergences the
chosen token is the target's rank-2 or rank-3 candidate (C50), and the plain model diverges from itself on 48 of
120 prompts when only its batch shape changes (C51). Under PREREG Amendment 2 every drafter passes. Speed
comparisons are therefore between outputs that agree up to such flips.

---

## 4. Drafters on high-fertility text (confirmatory)

### 4.1 The drafter ranking flips with the language

Table 1 gives the pre-registered Qwen3-4B result at one user. DFlash, the strongest learned drafter, is best on
English and weakest on Malayalam; the n-gram copier does the opposite.

**Table 1.** Speed-up over plain decoding, Qwen3-4B, vLLM, one user, report split, 100 items × 3 repeats
(95% CI). Confirmatory (C52).

| Drafter | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| n-gram copier, k = 8 | 1.40 [1.31, 1.48] | 2.31 [2.14, 2.47] | 3.11 [2.85, 3.36] | 3.00 [2.75, 3.25] | 3.11 [2.85, 3.38] | 2.97 [2.73, 3.21] |
| DFlash, k = 15 | 2.26 [2.11, 2.42] | 1.82 [1.74, 1.91] | 1.56 [1.49, 1.62] | 1.50 [1.46, 1.54] | 1.30 [1.26, 1.34] | 1.11 [1.09, 1.13] |

Relative to its own English acceptance length, the copier accepts 2.46–2.59× as many tokens per step on the four
Dravidian languages, while DFlash keeps only 0.46–0.66 (C53). On Qwen3-8B, DFlash keeps 0.40–0.53 (C66). H2 is
therefore confirmed for the copier and falsified for DFlash, and inconclusive overall under the pre-registered
multi-arm rule (C53, C66). G1 is YES for every drafter × model pair tested (C53, C67).

The DFlash language gap is not engine-specific. On SGLang its acceptance length is within 0.04 of vLLM's in every
language (C57). While running the SGLang check we found that SGLang's n-gram drafter keeps one corpus of all
earlier requests on the server: without a cache flush between cells, English acceptance was 4.70 and speed-up
3.80×; with a flush, 1.22 and 0.97× (C58). Repeated-prompt benchmarks of that drafter are inflated unless the
cache is flushed.

### 4.2 Pruned draft vocabularies cannot start a Dravidian character

On Qwen3-8B we tested two public EAGLE-3 heads: an English-trained head and a head retrained for Hindi and
Gujarati. Both draft over 32,000-token vocabularies (C26).

**Table 2.** Qwen3-8B, vLLM, one user, report split. Speed-up (95% CI) and acceptance length τ. Confirmatory
(C64, C65).

| Drafter | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| English EAGLE-3, speed-up | 1.95 | 1.18 | 1.00 [0.99, 1.01] | 1.03 [1.02, 1.04] | 1.02 [1.01, 1.03] | 0.97 [0.96, 0.98] |
| English EAGLE-3, τ | 2.44 | – | 1.14 | 1.18 | 1.18 | 1.16 |
| Hindi/Gujarati EAGLE-3, speed-up | 1.34 | 1.75 | 0.99 [0.98, 1.00] | 1.12 [1.11, 1.13] | 1.07 [1.06, 1.08] | 0.97 [0.96, 0.97] |
| Hindi/Gujarati EAGLE-3, τ | 1.53 | 2.00 | 1.10 | 1.25 | 1.19 | 1.10 |
| DFlash, speed-up | 2.28 | 1.70 | 1.29 [1.26, 1.32] | 1.13 [1.11, 1.15] | 1.24 [1.21, 1.26] | 0.96 [0.95, 0.97] |

Every Dravidian upper CI of τ is below the pre-registered collapse threshold of 1.5 and below 0.9× the head's
own English τ: H1 is confirmed in all four languages (C65). Repeated baselines on Qwen3-8B moved by 2–3% between
sessions, so effects within a few percent of 1.0 should be read as "no gain", not as measured slowdowns (C67).

The mechanism is visible before any GPU run. Reading each head's draft vocabulary from its checkpoint and
weighting by token frequency in Dravidian reference text, the English head covers 0.0–0.1% of the tokens that
*begin* a Dravidian character and 91–93% of continuation bytes; the Hindi/Gujarati head covers 0–12.6% of lead
bytes (C35). Every Dravidian character begins with a token these heads cannot propose, so every accepted run ends
at the next character boundary. An oracle drafter restricted to each head's vocabulary is capped at τ ≈ 1.46–1.66
(English head) and 1.61–1.75 (Hindi/Gujarati head) on Dravidian text, *independent of draft length*, against
3.51 for English at k = 3 (C39). The measured τ of 1.10–1.25 sits below that ceiling (C65). We provide the
coverage and ceiling computation as a standalone check (`speccheck`, Section 12).

![Figure 1: Token tax and fragmentation per language. Left: Qwen3 tokens per sentence relative to English on FLORES-200 devtest (hi 4.46, ta 6.18, te 7.02, kn 6.95, ml 7.31; results/tables/token_tax.csv, C22). Right: share of byte-fragment tokens in reference text by language (results/tables/fragmentation_ref.csv, C19), with the frequency-weighted lead-byte coverage of the two public EAGLE-3 draft vocabularies overlaid (results/tables/coverage_ref.csv, C35).](figures/fig1.svg)

### 4.3 Why the copier wins: fragments repeat

The copier's advantage is the other side of the same coin. Fragment sequences of frequent characters recur
within an answer and between prompt and answer, so a copier that matches recent tokens can continue them. At
Dravidian fragment-continuation positions the copier's acceptance rate is 0.675, against an English all-position
rate of 0.212; DFlash's is 0.415 against 0.647 (C55). H3 is thus confirmed for the copier and falsified for
DFlash on Qwen3-4B, and on Qwen3-8B DFlash is again falsified (0.326 vs 0.651) (C66). G2 is NO: the pre-registered
joint rule fails because the copier has no English-minus-Dravidian gap to explain (C55).

The copier's gain depends on the task, which matters for the later sections. In exploratory breakdowns of the same
logs, its Dravidian speed-up at one user is 3.8–4.1× on QA and summarisation, 2.2–2.4× on chat and 1.3–1.6× on
translation, where the answer cannot copy the prompt (C56).

### 4.4 Robustness (exploratory)

- **Sampling** (temperature 0.7): one-user speed-ups are unchanged (copier 2.97–3.19×, DFlash 1.14–1.56× on
  Dravidian text); at 8 users the copier's Dravidian/English advantage falls to 0.82 of its greedy value with
  unchanged acceptance, so batched serving, not acceptance, causes it (C68). A sampling-distribution test on
  Qwen3-4B in float32 passes for both drafters (C73).
- **Longer answers** (up to 1,024 tokens): Dravidian copier speed-ups rise to 3.72–4.43×; 10–30% of
  Indian-language answers still reach the cap, against 0% in English (C69).
- **Thinking mode:** Qwen3-4B reasons in English even for Indian-language prompts (5–7% of reasoning letters in
  the prompt's script), so the copier's Dravidian/English contrast falls by ×0.65 and DFlash's rises by ×1.29
  (C70, C71); sampling and answer length also differ from the reference run.
- **Other tokenizers:** the copier's Dravidian/English contrast falls with tokens per Dravidian word: Qwen3-4B
  2.05 (11.7), Navarasa 1.40 (5.1), Gemma 4 E4B 1.12 (3.0), Sarvam-1 1.03 (2.5) (C72). Its unusual Dravidian
  advantage is largely a property of Qwen3's tokenizer. Only Qwen3-4B, Gemma 4 E4B and Navarasa answered reliably
  in the expected script (C63).

---

## 5. Load decides

### 5.1 Every drafter's gain shrinks with users

H4 asked whether the load at which speculation stops paying differs by language. The pre-registered crossover is
the smallest grid concurrency whose Bonferroni-corrected upper bound on the speed-up is below 1.

**Table 3.** Crossover concurrency, Qwen3-4B, vLLM, grid 1–32 users. Confirmatory (C54).

| Drafter | en | ta | te | kn | ml |
|---|---|---|---|---|---|
| DFlash, k = 15 | 32 | 16 | 8 | 8 | 8 |
| n-gram copier, k = 8 | 8 | > 32 | > 32 | > 32 | > 32 |

H4 is confirmed (C54). At 32 users DFlash runs at 0.73× plain decoding on English and 0.40× on Malayalam (C54).
On Qwen3-8B at 8 users, both EAGLE-3 heads slow every Dravidian language (0.85–0.96×) and DFlash gives 0.66–0.83×
(C64). The energy picture follows: at 16 users DFlash spends 1.38–1.86× the GPU energy per Dravidian output word
of plain decoding, while the copier saves 16–28% (C56, C59).

These are the break-even curves of Section 2.3 in action. A learned drafter with τ around 1.1–1.6 on Dravidian
text clears the bar only at low load; the copier's higher Dravidian τ clears it for longer.

![Figure 2: Speed-up over plain decoding vs concurrent users (1, 2, 4, 8, 16, 32) for the n-gram copier and DFlash on Qwen3-4B, one panel per language, with 95% paired-bootstrap CIs and the pre-registered crossover marked (results/tables/confirm_vllm_4b_confirm.csv; C52, C54).](figures/fig2.svg)

### 5.2 Longer drafts help only at low load

Before tuning the copier we tested the obvious lever, longer copier drafts (exploratory, report items reused). A
16-token n-gram copier gives ×1.25 the 8-token copier's Dravidian speed at one user but ×0.64 at 32 users; a
24-token copier ×1.26 and ×0.61; vLLM's suffix drafter without adaptive verification ×1.26 and ×0.69 (C74).
Every setting is slower than the 8-token copier at 32 users. The fitted step-cost model predicts the loss of long
drafts under load, although it overstates it for English at 32 users (C80).

### 5.3 Adaptive verification: the tuned copier

Adaptive verification lets the suffix drafter draft long when the GPU has room and short when it does not. Against
the 8-token n-gram copier, the tuned copier gives ×1.37 [1.33, 1.41], ×2.23 and ×1.14 on Dravidian text at 1, 8
and 32 users on Qwen3-4B, ×1.10 on English at one user (C77); ×1.21–1.45 on Qwen3-8B (C78); and ×1.13–2.03 on
Gemma 4 E4B (C79) (all exploratory, report items reused). Part of the 8-user gain on Qwen3-4B comes from the
Triton attention backend itself: the plain n-gram copier on Triton is ×1.27 its FlashAttention speed at 8 users
(C77). The tuned copier is the best lossless setup we found and is the reference for everything that follows.

### 5.4 A trained Indian-language head: high acceptance, lost under load

Every gain so far on Dravidian text came from copying, which is bounded by how much of an answer repeats earlier
text. To learn to *continue* Dravidian text we trained an EAGLE-3 head for Qwen3-4B (H-ind) on the target's own
greedy answers to 44,796 leakage-guarded prompts in five Indian languages and English (D-035, Amendment 2), with
hidden states generated on the fly by a vLLM server on the same GPU. We also built a vLLM plug-in, the *hybrid*,
that per request and step uses the copier's draft when its match continues for at least 10 tokens and the head's
draft otherwise, and skips the head on steps where every request copies (D-035, Amendment 3).

Design, arms and pass rule were fixed before training, and the hybrid setting on the tuning split before any
report item was run (D-035). To pass, the hybrid needed at least 1.10× the tuned copier on Dravidian text at one
user (CI above 1) and a CI not entirely below 1 at 8 and 32 users.

**Table 4.** Pre-set D-035 test, Qwen3-4B, vLLM, first 50 report items per language (report items reused for
exploratory tests), 256 tokens, ABBA order. Dravidian speed-up over plain decoding and τ at one user. Exploratory
(C89).

| System | 1 user | 8 users | 32 users | τ at 1 user |
|---|---|---|---|---|
| Tuned copier (A7) | 3.40 | 2.58 | 1.77 | 5.61 |
| H-ind head alone (A11) | 2.91 | 2.32 | 1.71 | 4.15 |
| Hybrid, copier + head (A12) | 3.73 | 2.22 | 1.42 | 6.28 |
| **Hybrid ÷ tuned copier** | **1.097 [1.06, 1.13]** | **0.86 [0.83, 0.90]** | **0.80 [0.76, 0.85]** | |

The head learns Dravidian text: τ 4.15 on Dravidian report items, against 1.10–1.25 for the public heads (C89,
C65). But the hybrid reaches 1.097× the tuned copier at one user (bar 1.10), and its CI lies entirely below 1 at 8
and 32 users. **It fails the pass rule** (C89). The head alone is slower than the copier at every load on Dravidian
text (0.86 / 0.90 / 0.97) (C89). A later per-language analysis found same-arm drift between ABBA repeats of up to
1.90× at 32 users, so the 8- and 32-user CIs in Table 4 are too narrow; the one-user verdict is stable across
repeats (hybrid ÷ copier 1.03–1.23 per repeat) (C98). The English-only control head that would attribute the
acceptance gain to Indian-language training was not trained, so that attribution is untested (C89).

The task split from Section 4.3 reappears: on the tuning split, the copier leads on summaries and QA and the head
on translation (2.5× vs 1.3× at one user) (C88). The hybrid exists to pick per request, and at one user it does.

### 5.5 A governor that picks per step, and the standing cost of a head

If the hybrid's head costs more than it returns under load, a controller could switch it off under load. We built
one (D-039): the same plug-in, but on steps where some request would use the head, an epsilon-greedy bandit per
batch-size bucket chooses head on or off from the measured tokens per millisecond of earlier steps. Its pass rule
asked for at least 1.05× the tuned copier at one user and at least 0.97× at 8 and 32 users (D-039).

On the tuning split, the governor gives 1.07× / 0.88× / 0.80× the tuned copier on Dravidian text at 1 / 8 / 32
users: it keeps the hybrid's one-user gain but stays below the copier under load, and **fails** (C101).

A diagnostic explains why. With the head forced off on *every* step, the plug-in still runs at 0.47–0.89× the
plain copier's per-token speed on English, Tamil and Telugu at 32 users (0.71–1.08× at 8 users), at the same
acceptance (C102). Carrying an EAGLE-3 head in the engine costs speed under load even when it never drafts, for
example to keep the target's auxiliary hidden states and the plug-in's bookkeeping (D-039). Earlier
instrumentation showed the head's first step alone costs about 3.4 ms per step (17.1 vs 13.7 ms for the copier
alone) (C87). No per-step choice inside one engine can remove a standing cost. The load-aware choice between a
head and a copier belongs in request routing (send low-load traffic to a head-equipped server, high-load traffic
to a copier-only server), not in drafter selection inside the engine. C102 rests on one repeat pair and is
heat-sensitive at 8 users.

![Figure 5: Break-even acceptance length vs concurrent users from the step-cost model, τ > (a + b·c·(1+k)) / (a + b·c), for Qwen3-4B (a = 10.2 ms, b = 0.14 ms/token; C80) at k = 3, 8 and 15, and for Qwen3-8B (C96), with measured Dravidian τ overlaid: public EAGLE-3 heads (C65), DFlash (C52/C53), n-gram copier, tuned copier, H-ind head and hybrid (C89) (results/tables/costmodel_confirm_vllm_4b.json, results/tables/costmodel_explore_f1_vllm_8b.json). Laptop-specific; a/b is a fitted scale, not a measured crossover.](figures/fig5.svg)

---

## 6. Tokenizer vs speculation

Sections 4 and 5 show that the drafter cannot recover the tax under load. The remaining lever is the tax itself:
a model whose tokenizer needs fewer tokens per word. Gemma 4 E4B needs 1.46–1.90× English tokens on the four
Dravidian languages where Qwen3 needs 6.18–7.31× (C91), a 3.72–4.31× difference in tokens per Dravidian word
(C110).

### 6.1 A controlled head-to-head

We compared Qwen3-4B and Gemma 4 E4B, each plain and with the tuned copier, in one session with model order
Qwen, Gemma, Gemma, Qwen, a cool-down to 78 °C before each cell, 29 never-used report items per language (QA and
translation, which have bounded answers) and answers up to 1,024 tokens (D-038). The two repeats per model agree
within 1–14% (C99). This run replaces an earlier, flawed comparison that used one of two repeats, unequal answer
lengths and two separate runs (C95, C97: superseded).

**Table 5.** Per-user words/s ratio, Gemma 4 E4B / Qwen3-4B, pooled over two repeats. "Qwen best" is the faster
of Qwen3-4B plain and Qwen3-4B + tuned copier (the copier in every Dravidian cell). Exploratory (C99).

| Language | Gemma plain / Qwen best, 1 user | 8 users | 32 users* | Gemma best / Qwen best, 1 / 8 / 32 users |
|---|---|---|---|---|
| te | 0.85 | 0.79 | 2.56 | |
| ta | 0.60 | 1.10 | 1.89 | |
| kn | 0.67 | 0.63 | 2.07 | |
| ml | 0.80 | 0.75 | 2.33 | |
| Dravidian range | 0.60–0.85 | 0.63–1.10 | 1.89–2.56 | 1.15–1.75 / 1.38–2.11 / 2.36–3.80 |
| hi | | | | 1.65 / 2.00 / 1.84 |
| en | | | | 0.91 / 1.06 / 0.85 |

\* With 29 prompts per cell, the "32-user" cells peak at 29 requests in flight (C99, D-040).

At one user, Qwen3-4B with the copier is faster than Gemma without one (0.60–0.85×). At 32 users the order
reverses: Gemma with no drafter is 1.89–2.56× faster per user on Dravidian text than Qwen3-4B with its best
drafter, and with the copier on both models Gemma leads at every load (C99). On English, Qwen3-4B with the copier
stays slightly faster at 1 and 32 users (C99).

The speed comparison is not bought with worse answers. On the same items, Gemma 4 E4B's translations score chrF
58.3–62.5 into the four Dravidian languages against 25.0–32.1 for Qwen3-4B; QA gold-answer presence is equal in
Tamil, Telugu, Kannada and English and higher for Gemma in Malayalam and Hindi (18 QA items per language) (C100).
Qwen3-4B's Dravidian answers hit the 1,024-token cap 9–21% of the time; Gemma's never do (C99). The chrF
implementation is our own sentence-level one, not sacreBLEU, and the QA sample is small (C100).

### 6.2 Same weights, two vocabularies

Table 5 compares two model families. A reader can fairly ask whether Gemma 4 E4B is simply a more efficient
model. We isolate the tokenizer with the vocabulary-extended Qwen3-4B from Section 8.3: the same weights plus
24,000 Indian-language word tokens (175,669-token vocabulary). Its answer quality is worse (C92), but the cost of a
decoding step does not depend on answer quality. We ran both models with identical prompt ids, 512 output tokens
with end-of-sequence ignored, at 1–96 users, in ABBA order (D-042), with a prediction set before the data: a GPU
tokens/s ratio of about 1.0.

The prediction held. The swapped model's GPU tokens/s is 0.987–1.004× the original's at every load (repeats agree
within 0–2.6%, one cell 8.7%) (C109). The larger output layer costs nothing measurable. Since words/s equals
tokens/s divided by tokens per word, and the swap cuts tokens per word to 0.34× (Telugu), 0.50× (Hindi) and
0.96× (English) (C92), the words/s gain at every load is 2.90–2.95× for Telugu, 1.98–1.99× for Hindi and
1.03–1.05× for English (C109). This gain assumes a swap that keeps answer quality, which ours does not (C92).
The two swap runs lack run manifests because of a schema error recorded in C109.

### 6.3 English as a control

The second check needs no new GPU data. Both tokenizers need about the same tokens per English word (Qwen3/Gemma
ratio 1.02×; C110), so the English Gemma/Qwen throughput ratio estimates how much more efficient Gemma 4 E4B is as a
model, independent of tokenizer. Dividing each language's ratio by it leaves the part attributable to the language.

**Table 6.** Gemma 4 E4B / Qwen3-4B plain GPU words/s at 96 users (pooled capacity curves), the same divided by
the English ratio, and the Qwen3/Gemma tokens-per-word ratio on FLORES. Exploratory (C110).

| | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| GPU words/s ratio, plain | 1.35 | 3.59 | 3.84 | 4.65 | 3.54 | 4.27 |
| ÷ English ratio | 1.00 | 2.66 | 2.85 | 3.45 | 2.63 | 3.17 |
| Tokens-per-word ratio | 1.02 | 3.48 | 4.31 | 4.06 | 3.72 | 4.03 |

After removing Gemma's 1.35× English edge, its lead on Indian languages is 2.63–3.45×, against a tokens-per-word
ratio of 3.48–4.31× (C110). The remainder is not attributable to the tokenizer by this method, and the method
assumes the model-efficiency part is the same for every language (C110). With that caveat, the tokenizer
explains most of the Gemma/Qwen capacity gap, not all of it.

### 6.4 Beyond one model pair

Both checks above rest on Qwen3-4B and Gemma 4 E4B. Two further tests ask whether the effect is specific to them
(D-044, design and pass rule fixed before data).

**Same weights, second family.** We added the same 24,000 Indian word tokens to OpenHathi-7B, a Llama-2-architecture
model with a 48,064-token vocabulary and full multi-head attention, without training: a 50% larger vocabulary,
against 16% for Qwen3-4B. With identical prompt ids and fixed 512-token answers, its GPU tokens/s stayed at
0.957–1.008× the original's at 1–64 users across two ABBA repeats, so Telugu words/s rise 2.21–2.26× (C115).
Even a 50% larger output layer does not measurably change the per-token cost of a 7B model.

**Seven models, four families.** We measured GPU tokens/s at fixed 512-token answers for Qwen3-4B, Qwen3-8B,
Qwen2.5-7B, Gemma 4 E4B, two Llama-2 derivatives (OpenHathi-7B, Tamil-LLaMA-7B) and Sarvam-1 (2.5B), and converted to
words/s with each tokenizer's tokens per word (C114).

**Table 7.** Words/s one GPU produces at 64 users, fixed 512-token answers, and tokens per word (FLORES). Exploratory (C114).

| Model (family) | Telugu words/s | tokens/word | Tamil words/s | tokens/word |
|---|---|---|---|---|
| Sarvam-1 (Sarvam, 2.5B) | 2,208 | 2.11 | 2,181 | 2.16 |
| Gemma 4 E4B (Gemma) | 1,089 | 2.81 | 1,316 | 2.35 |
| Qwen3-4B (Qwen) | 277 | 11.41 | 313 | 10.14 |
| Qwen2.5-7B (Qwen) | 207 | 11.41 | 239 | 10.14 |
| Qwen3-8B (Qwen) | 131 | 11.41 | 149 | 10.14 |
| Tamil-LLaMA-7B (Llama-2) | 126 | 8.10 | 596 | 1.79 |
| OpenHathi-7B (Llama-2) | 44 | 19.59 | 86 | 10.93 |

Across models, Indian-language words/s rank with the inverse of tokens per word (Spearman ρ 0.74–0.93 at every
load for Hindi, Tamil and Telugu) and not with parameter count (ρ −0.27 to −0.61) (C114). A second pass with the
model order reversed reproduces the measurements (median pass ratio 1.01) and the ranking (C116), but with only seven
models a bootstrap over models gives wide intervals (lower bounds −0.12 to 0.64; for Telugu at 32–64 users the
interval reaches zero) (C116). The ranking is therefore consistent rather than statistically established; the
causal argument rests on the same-weights swaps (C109, C115). Writing log words/s as
log tokens/s minus log tokens per word, 53–86% of the cross-model variance comes from the tokens-per-word term
(C114); the split ignores their covariance, since the fastest model here (Sarvam-1) also has the best tokenizer.
The cleanest case is inside one model: Tamil-LLaMA, whose vocabulary was extended for Tamil only, serves 596 Tamil
and 126 Telugu words/s at 64 users at nearly the same tokens/s, because it needs 1.79 tokens per Tamil word and
8.10 per Telugu word (C114). Under load, how many words a GPU serves in a language follows how the model's tokenizer
splits that language, across families and sizes.

---

## 7. Capacity: users per GPU

The question an operator asks is not "how fast is one answer" but "how many users can one GPU serve at a given
per-user speed". We measured capacity curves to answer it.

### 7.1 Capacity curves

Each cell runs c closed-loop users with max(16, 2c) never-used report prompts so that every user stays busy,
answers up to 1,024 tokens, and the engine batch cap raised to 64 (pass 1, D-040) or 128 (pass 2, D-041). Pass 2
reverses the model order and covers all six languages up to 96 users (C106).

**Agreement between passes.** On the 84 cells both passes share, the median per-user words/s ratio is 0.99
(range 0.59–1.18); 10 cells differ by more than 15%, 7 of them Qwen3-4B + copier at 4–32 users, the region where
its per-user speed falls off (C106). We report the disagreement rather than averaging it away.

**Per-user speed.** At one user, Qwen3-4B + copier is faster than Gemma + copier on English (110 vs 91 words/s)
but slower on Hindi (51 vs 84) and Telugu (35 vs 50) (C103). On Telugu, Qwen3-4B + copier per-user speed falls
from 33 to 13 words/s between 8 and 16 users (Gemma + copier: 45 to 28) (C103).

**Saturated throughput.** Gemma 4 E4B's total words/s levels off by about 48 users.

**Table 8.** Gemma 4 E4B total GPU words/s (best setting, pooled passes) at 48 and 96 users, and the ratio of
Gemma best to Qwen3-4B best GPU words/s at 96 users. Exploratory (C106).

| | en | hi | ta | te | kn | ml |
|---|---|---|---|---|---|---|
| Gemma 4 E4B words/s, 48 users | 970 | 1,044 | 609 | 611 | 519 (64 users) | 548 |
| Gemma 4 E4B words/s, 96 users | 1,111 | 1,062 | 612 | 653 | 501 | 504 |
| Gemma best / Qwen3-4B best, 96 users | 1.03× | 2.61× | 2.48× | 2.95× | 2.43× | 2.81× |

At 96 users, one GPU serves 2.43–2.95× the Dravidian words per second and 2.61× the Hindi words per second with
Gemma 4 E4B as with Qwen3-4B and its best drafter, and about the same English words per second (C106). Pass 1
alone gave 3.0× for Telugu, 2.6× for Hindi and 1.3× for English at 48 users (C103). This saturated-throughput
ratio is the robust headline of the capacity study.

![Figure 3: Capacity curves. Per-user words/s (median over requests) vs concurrent users (1–96), Qwen3-4B plain and + tuned copier vs Gemma 4 E4B plain and + tuned copier, one panel per language, both passes shown where they overlap; inset: total GPU words/s vs users (results/tables/d041_capacity_pooled.json, results/tables/d041_agreement.json; C103, C106).](figures/fig3.svg)

### 7.2 A capacity calculator, with ranges

IndicRoute's calculator (D-040) interpolates the curves to find, for a language mix, a number of simultaneous
users and a guaranteed per-user speed at the 10th percentile, how many GPUs each serving choice needs. Separate
GPU pools per language are assumed; mixed pools are approximated as additive (C104).

**Table 9.** GPUs needed for 1,000 simultaneous users, mix Hindi 50% / English 30% / Telugu 20%, 10th-percentile
per-user target. All on Qwen3-4B + copier vs best Gemma 4 E4B setting. Exploratory (C107).

| Target | Pass 1 | Pass 2 | Pooled |
|---|---|---|---|
| 10 words/s | 39 vs 21 | 43 vs 12 | 40 vs 12 |
| 15 words/s | 58 vs 24 | 239 vs 20 | 76 vs 21 |

The GPU counts move a lot between passes when a system's per-user speed sits near the target: Qwen3-4B + copier
needs 58 GPUs at 15 words/s from pass 1 and 239 from pass 2, because its per-user speed falls off near that target
(C107). We therefore present calculator outputs as ranges and use the saturated-throughput ratio (Table 8) as the
comparison that does not depend on where a target falls. For a Dravidian-only mix at 10 words/s, the pooled
curves give 115 GPUs on Qwen3-4B + copier against 23 on Gemma 4 E4B (C107).

![Figure 4: GPUs needed for 1,000 simultaneous users vs guaranteed 10th-percentile per-user speed (words/s), traffic mix hi 50% / en 30% / te 20%, for Qwen3-4B + copier, Gemma 4 E4B best setting and per-language routing; shaded bands span pass 1, pass 2 and pooled curves (python -m indicspec.route capacity on results/tables/d040_capacity.json and results/tables/d041_capacity_pooled.json; C104, C107).](figures/fig4.svg)

### 7.3 Routing between models adds little

IndicRoute also includes an OpenAI-compatible proxy that detects each request's script and sends it to the
backend that is fastest for that language at the current load. Routing per language adds 1–4% over the best
single Gemma 4 E4B setting in the calculator (C107), because Gemma wins every language at the loads that bind.
In a live test against one vLLM server, the proxy's own overhead is 0–5% (C105); both backend labels pointed at
one server, because the two models do not fit in 24 GB together (C105). For these two models, the decision that
matters is the model, chosen per deployment by its tokenizer, not per request.

### 7.4 Random arrivals

Closed-loop load holds the number of users fixed. Production traffic arrives at random. We ran Poisson arrivals at
0.5, 1 and 2 requests/s, 64 requests per cell, on English and Telugu (D-041). These rates turned out to be light
load: the GPU produced at most about 110–155 of its roughly 600 (Telugu) or 1,000 (English) saturated words/s
(C108).

**Table 10.** Poisson arrivals at 0.5 / 1 / 2 requests/s, per-user words/s (mean; 10th percentile in brackets).
Exploratory, light load (C108).

| System | Telugu | English |
|---|---|---|
| Gemma 4 E4B + copier | 46.8 / 45.1 / 42.4 (p10 25.3 / 24.2 / 23.0) | 80.2 / 78.1 / 74.4 |
| Gemma 4 E4B plain | 23.5 / 22.8 / 21.9 | – |
| Qwen3-4B + copier | 29.1 / 25.8 / 19.9 (p10 12.3 / 10.1 / 8.5) | 93.7 / 90.5 / 83.6 |

At these light loads the closed-loop ordering holds. On Telugu, Gemma + copier is faster per user than Qwen3-4B +
copier, and Qwen3-4B + copier already degrades as the rate rises; the 90th-percentile time to first token is
0.09–0.11 s for Gemma against 0.23–0.32 s for Qwen3-4B + copier (C108). On English, Qwen3-4B + copier is fastest
(C108). Note that at light load Gemma *with* the copier is about twice as fast per user on Telugu as Gemma plain:
speculation still refunds latency when there is spare compute.

**Saturating arrivals.** Raising the rate to 4, 8 and 12 requests/s (125 requests per cell, D-043, design fixed
before data) shows the capacity gap as waiting time (C113):

| Telugu, Poisson | 4 req/s | 8 req/s | 12 req/s |
|---|---|---|---|
| Gemma 4 E4B + copier: per-user words/s (p10) | 36.4 (19.6) | 28.9 (16.6) | 20.6 (12.3) |
| Gemma 4 E4B + copier: first token p90 | 0.12 s | 0.16 s | 0.22 s |
| Qwen3-4B + copier: per-user words/s (p10) | 9.6 (3.6) | 4.1 (2.3) | 3.4 (2.1) |
| Qwen3-4B + copier: first token p90 | 0.62 s | 4.00 s | 7.40 s |
| GPU words/s, Gemma + copier / Qwen + copier | 187 / 173 | 340 / 207 | 437 / 207 |

Qwen3-4B + copier saturates on Telugu at about 207 words/s; beyond that, requests queue and the slowest tenth of
users wait 4–7 s for their first token. Gemma 4 E4B + copier carries the same arrival rates with first tokens within
0.22 s and is not yet saturated at 12 requests/s. On English, Qwen3-4B + copier leads at 4 requests/s (72.1 vs 69.5
words/s per user) and falls behind from 8 requests/s (49.4 vs 60.7; 31.7 vs 51.8 at 12) (C113). This is the
production form of the capacity result: for the same Indian-language traffic, one model meets a latency target that
the other misses by an order of magnitude.

---

## 8. What we tried that did not work, and why

Each attempt below was tested against a rule fixed before its data. We report them because each one tests the
argument of Section 2.4 from a different side.

### 8.1 Byte completion: filling the copier's empty steps

The copier finds no match on 85% of English steps, 64% of Hindi steps and 48% of Dravidian steps (C81). For those
steps we built a fallback that drafts from a successor table built from plain text, completing the current
partial UTF-8 character and the likely next characters. Offline, it raises replayed Dravidian tokens per step
from 2.90 to 3.89 (C81). In vLLM on top of the tuned copier, the first version gave ×1.05 / ×0.76 / ×1.03 on
Dravidian text at 1 / 8 / 32 users on Qwen3-4B and cost English up to ×0.52 at 32 users (C82). Diagnosis: the
tuned copier already drafts on about 85% of Dravidian steps, so few steps are left to fill, and the fallback's
English confidences were far too high (predicted 0.42, actual 0.08) (C82). A script-gated, smoothed second version
removed the English loss but gave only ×1.065 [1.044, 1.087] on Dravidian text at one user and ×0.885 at 8 users
(C83). An SGLang variant gave ×1.034–1.070 (C84). All miss the pre-set 1.10 bar. The gain is real but small,
because under the tuned copier the empty steps are a small share.

The measurement procedure became a tool, `fastserve`, which picks the fastest setting that is never slower than
plain decoding on a user's own model and prompts; on two models used nowhere else it picked the byte-completion
variant (C85; small, one repeat).

### 8.2 Text-level drafting with a low-fertility drafter

If the target's tokenizer is the problem, a drafter with a better tokenizer could draft *text*, which is then
re-tokenised for the target and verified losslessly. One drafter token would then cover several target tokens.
An offline replay against 384 Qwen3-4B answers tested this before any training (D-036). Off-the-shelf drafters
reached 3.05 (Qwen3-0.6B), 3.47 (Sarvam-1) and 3.78 (Gemma 4 E4B) Dravidian target tokens per step, against 5.55
for the copier, and cost 2.5–15.0 ms per step on this GPU (C90). Projected at 8 users with the step-cost model,
they fall to 0.45–1.11× plain decoding, against 3.81 for the copier (C90). The idea's ceiling is large: an oracle
that drafts exactly the next word is worth 11.48 target tokens per step and projects 5.76× at 8 users (C90). The
bottleneck is drafter accuracy and cost, not the verification scheme: Gemma 4 E4B predicts Qwen3-4B's next
Dravidian word only 22.8% of the time (C76). No-go under the pre-set rule (C90).

### 8.3 Swapping the vocabulary of a trained model

The direct fix is to change the tokenizer of the deployed model. We added 24,000 Indian-language word tokens to
Qwen3-4B, initialised them as the mean of their pieces, and trained only the new rows and rank-16 adapters by
self-distillation on the model's own answers for 150 minutes (D-037). Dravidian tokens per word fell to 0.39× the
original's (C92). Quality did not hold: translation chrF dropped by 3–13 points in the Indian languages and 8 points
in English, Indian-language QA gold presence dropped 6–17 points, and looping answers roughly doubled (43 to 82
of 320) (C92). On held-out answers never trained on, the swapped model's loss per character on Indian-language
text was 2.4× the original's and got worse with 30 more minutes of training (C93). A second recipe that froze the
original weights protected English (it even improved) but reduced the Indian-language loss too slowly
(0.594 nats/char after 40 minutes, original 0.126) (C94). Across our three short recipes (at most three
GPU-hours, hard-label self-distillation, small evaluation sets) the swapped model stayed 2.4–4.7× worse per
character (C93, C94). This does not show that vocabulary retrofits cannot work; it shows that ours did not, within
a single-GPU budget. It did produce the model used in Section 6.2.

### 8.4 Other dead ends

- **A script-aware copier** that keeps separate n-gram tables per script reached ×1.33 the 8-token copier on
  Dravidian text at one user but lost 6% on English, failing its rule (C77).
- **A small same-tokenizer drafter** (Qwen3-0.6B) predicts only 10% of Qwen3-4B's next Dravidian words (C76).

---

## 9. Limitations

- **One consumer GPU.** Every measurement comes from one RTX 5090 Laptop GPU under WSL2 (C23). The step-cost
  parameters are laptop-specific; on a data-centre GPU the fitted scale a/b is expected to be much larger
  (not measured here), so the break-even curves move. Ratios between drafters, languages and models are the result; absolute words/s are not.
- **Heat.** Laptop thermal regimes split cells into fast and slow (C82). ABBA order and a cool-down reduce but do
  not remove this; same-arm drift reached 1.90× in some 32-user cells (C98).
- **Model comparison.** Gemma 4 E4B and Qwen3-4B differ in architecture, training and tokenizer at once. The
  same-weights vocabulary test (C109) and the English control (C110) isolate the tokenizer; the cross-model copier
  test (C72) supports the direction. The English control assumes the model-efficiency part is the same across
  languages (C110). The seven-model comparison (C114) is one pass, mixes sizes and attention layouts, and its
  variance split ignores the covariance between fast models and good tokenizers.
- **The swap lost quality.** The same-weights result measures step cost, which does not depend on answer
  quality; the words/s gain it implies requires a swap that keeps quality, which ours does not (C92, C109).
- **Calculator sensitivity.** GPU counts depend strongly on where a system's per-user speed falls relative to the
  target (C107). Use ranges, and the saturated-throughput ratio for comparisons.
- **Load models.** Closed-loop load and Poisson arrivals (C108, C113), English and Telugu only for Poisson, one
  pass, 64–125 requests per cell.
- **Sample sizes.** Confirmatory cells use 100 items × 3 repeats; most exploratory cells use 16–50 items and one
  or two repeats. D-038's "32-user" cells peaked at 29 requests in flight (C99).
- **Item reuse.** The first 50 report items per language were reused across several exploratory tests; those
  results are not held-out (D-038).
- **Quality metrics.** Automatic proxies only (chrF against one reference, QA gold presence on 18 items per
  language) (C100); chat prompts are machine-translated; chat answers are not scored.
- **Scope.** Confirmatory evidence covers Qwen3 only. Thinking mode changes the picture because Qwen3 reasons in
  English (C70, C71).
- **Equality.** "Lossless" holds up to bf16 near-ties, which plain decoding shows too (C50, C51).

---

## 10. Practical guidance

For teams serving Indian-language (or other high-fertility) traffic:

1. **Measure fertility first.** Count tokens per word for each language you serve on parallel text, with your
   model's tokenizer (`taxcheck` reproduces published figures to within 0.1; C91). A 4–7× tax (C22) is a capacity
   problem before it is a latency problem.
2. **Pick the model by capacity curves, not by single-user speed.** At one user Qwen3-4B + copier can beat a
   better-tokenized model (C99, C103); at 32–96 users the better tokenizer serves 2.43–2.95× the Dravidian words
   per GPU (C106). Measure per-user words/s and GPU words/s at the loads you expect, per language.
3. **Use a copier for Indian-language traffic, with adaptive verification.** On Qwen3-4B, vLLM suffix decoding
   with adaptive verification beats the stock n-gram copier at every load we measured (C77). On sm_120 GPUs it
   needs the Triton attention backend (D-032).
4. **Do not deploy English-trained learned drafters for Dravidian traffic.** Pruned EAGLE-3 vocabularies cannot
   propose the first byte of a Dravidian character (C35, C39); check any head before deploying it (`speccheck`).
5. **Do not keep a learned head loaded on a server that runs under load.** Even a head trained for the language
   (τ 4.15) loses to the copier at 8 and 32 users, and carrying one costs speed when idle (C89, C102). If a head
   helps your low-load traffic, put it on a separate server and route by load.
6. **Size with ranges.** Calculator GPU counts are sensitive near the speed target (C107); plan with the range
   from repeated passes, not one number.
7. **Benchmark carefully.** Flush SGLang's n-gram cache between cells (C58), control laptop or workstation heat
   (C82, C98), and compare estimators only within one table.

---

## 11. Related work

**Token tax.** Measurements of tokenizer fertility across Indian languages [1] establish the token counts we
reproduce with `taxcheck` (C91); token-tax tools exist as packages ([tokentax](https://pypi.org/project/tokentax/)).
These works count tokens; we measure what the count costs in serving. Tokenizer failure modes for low-resource
scripts are discussed in [When Tokenizers Fail](https://arxiv.org/html/2608.27658).

**Speculative decoding under batching.** That speculation's gain fades as batch size grows is known in general
([Liu et al., arXiv 2601.11580](https://arxiv.org/abs/2601.11580); SPEED-Bench [3]; [Hydra](https://arxiv.org/pdf/2402.05109)),
with MagicDec ([arXiv 2408.11049](https://arxiv.org/abs/2408.11049)) as a counterpoint for long-context regimes.
Linear step-cost models are used by SmartSpec ([arXiv 2406.14066](https://arxiv.org/html/2406.14066v1)) to adapt
speculation to load; load-aware speculation is also implemented in vLLM's adaptive verification, in Nightjar
([arXiv 2512.22420](https://arxiv.org/html/2512.22420v2)) and proposed for SGLang. DFlash [4] and DSpark
([arXiv 2607.05147](https://arxiv.org/abs/2607.05147)) are recent block drafters for Qwen3; model-free n-gram
drafting is studied in SSSD ([arXiv 2411.05894](https://arxiv.org/abs/2411.05894)). We add the language axis.

**Multilingual speculative decoding.** AdaSpec (Do, Le and Nguyen, AAAI 2026, doi:10.1609/aaai.v40i36.40307) trains language-specific drafters on self-generated data with a compact per-language draft vocabulary (up to 2.3× over EAGLE-2 on Multi-SpecBench: en, de, fr, es, zh, ja, vi); its sibling UniSpec (ACL 2026) evaluates at batch size 1 in Hugging Face Transformers and reports 2.10× falling to 1.73× from batch 1 to 5. Our H-ind head follows the same recipe and reaches τ 4.15; its draft vocabulary covers 100% of Dravidian character-start tokens (oracle ceiling 3.98–3.99 at k = 3, equal to the full vocabulary) against 0–6.2% and 1.45–1.74 for the public heads (C118). It still loses to a copier at 8–96 users in vLLM, on languages these benchmarks do not cover. Paudel et al. ([arXiv 2605.30580](https://arxiv.org/html/2605.30580v2)) find
near-1× speed-ups across 11 low-resource languages and that n-gram drafters beat small neural ones, without
Dravidian languages. UniSpec ([ACL 2026](https://aclanthology.org/2026.acl-long.285/)) covers seven languages, none
Indian. DictSpec ([UNLP 2026](https://aclanthology.org/2026.unlp-1.15/)) uses
dictionary n-gram drafting for high-fertility non-Latin scripts (Ukrainian, Crimean Tatar) in vLLM and is the
closest relative of our copier results. A public Hindi/Gujarati EAGLE-3 head for Qwen3-8B
([SwitchXDDD](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b)) rebuilds the draft vocabulary for
Indic scripts; we show that this does not transfer to Dravidian scripts (C35). A public EAGLE-3 head for Sarvam-30B
([sulabhkatiyar/eagle3-sarvam-30b](https://huggingface.co/sulabhkatiyar/eagle3-sarvam-30b)) is trained with
Dravidian data on a lower-fertility target. The closest prior work is phrase-level speculative decoding on a frozen
target [2], which reports Telugu, Kannada and Hindi speed-ups on
Qwen3-4B with a phrase-vocabulary head using Hugging Face `generate()` at batch one; it does not evaluate serving
engines, concurrency or Malayalam. Cross-tokenizer drafting is studied in TokenTiming
([arXiv 2510.15545](https://arxiv.org/abs/2510.15545)); our text-level replay (Section 8.2) is a multilingual,
load-aware test of the same idea.

**Vocabulary adaptation.** Zero-Shot Tokenizer Transfer ([arXiv 2405.07883](https://arxiv.org/pdf/2405.07883)),
In-Place Tokenizer Expansion ([arXiv 2607.15232](https://arxiv.org/pdf/2607.15232)), language-specific vocabulary
extension (Tejaswi et al.) ([arXiv 2406.14670](https://arxiv.org/html/2406.14670v2)), a Nepali study showing
that merge-based extension stalls at the pre-tokenizer ([arXiv 2610.33016](https://arxiv.org/pdf/2610.33016)) and
BrahmicTokenizer-131K ([arXiv 2605.29379](https://arxiv.org/pdf/2605.29379)) address the tax at its source. As far
as our searches found, none evaluates the result under multi-user serving load; our same-weights test (Section
6.2) supplies that measurement for step cost.

**What is new here.** Our searches (logged in the repository) found no prior work showing that a model with a
better tokenizer and no drafter beats a high-fertility model with its best drafter once many users share a GPU,
or stating that speculation refunds the token tax's latency but not its compute. Dravidian languages under load in
production engines, character-start coverage of draft vocabularies, and the copier's byte-fragment advantage are
partly new. A negative search is not proof of absence.

---

## 12. Reproducibility

Code, configs, append-only raw logs, the claim ledger and every decision record are in the repository
(https://github.com/pratx1906/indicspec, Apache-2.0). Benchmark sources keep their own licences; the repository
ships builders and checksums, not their text. GPU commands need Linux or WSL2 with vLLM 0.34.0 and SGLang 0.5.23
installed in separate environments (`bash env/install_engines.sh all`).

| What | Command | Claims |
|---|---|---|
| Rebuild benchmark, verify checksums | `make data` | – |
| Token tax and fragmentation (Qwen3) | `python -m indicspec.analysis.tokentax` | C19, C22 |
| Token tax across tokenizers | `python -m indicspec.tokens.taxcheck --tokenizer gpt4=tiktoken:cl100k_base ...` | C91 |
| Draft-vocabulary coverage | `python -m indicspec.analysis.tokentax --drafter ...` | C35 |
| Oracle ceiling | `python -m indicspec.analysis.oracle_bound` | C39 |
| Confirmatory sweep and verdicts | `bash scripts/sweep.sh configs/confirm_vllm_4b.yaml`; `python -m indicspec.analysis.confirm --run confirm_vllm_4b --run confirm_vllm_8b` | C52–C55, C64–C67 |
| Exploratory breakdowns | `python -m indicspec.analysis.breakdown --run confirm_vllm_4b` | C56, C59 |
| Cross-model copier test | `bash scripts/quick_topup.sh; python scripts/crossmodel_topup.py` | C72 |
| Step-cost model | `python -m indicspec.analysis.costmodel --fit confirm_vllm_4b --test explore_p1_lookup_vllm_4b`; `--fit explore_f1_vllm_8b --test explore_b1_vllm_qwen3-8b` | C80, C96 |
| Tuned copier and variants | `python -m indicspec.analysis.p1_engine --run explore_f1_vllm_4b ...` | C77–C79 |
| fastserve | `python -m indicspec.fastserve tune --model <snapshot> --n 8 --concurrency 1,8,32` | C85 |
| Text-level drafting replay | `bash scripts/d036_replay.sh` | C90 |
| Vocabulary swap and probes | `bash scripts/d037_chain.sh`; `bash scripts/d037_probe.sh`; `bash scripts/d037_v2_chain.sh` | C92–C94 |
| Gemma vs Qwen controlled rerun | `python scripts/words_per_s.py "tokvspec_*" --cap 1024 --out results/tables/d038_words_per_s.json`; `PYTHONPATH=src python scripts/d038_quality.py --out results/tables/d038_quality.json` | C99, C100 |
| Capacity curves | `python -m indicspec.analysis.capacity_curves "capacity_d04[01]_*" --out results/tables/d041_capacity_pooled.json`; `PYTHONPATH=src python scripts/d041_agreement.py --out results/tables/d041_agreement.json` | C103, C106 |
| Calculator | `python -m indicspec.route capacity --curves <table> --mix hi=0.5,en=0.3,te=0.2 --target <t> --users 1000` | C104, C107 |
| Proxy overhead | `PYTHONPATH=src python scripts/d040_proxy_test.py --curves results/tables/d040_capacity.json --out results/tables/d040_proxy_test.json` | C105 |
| Poisson arrivals | `PYTHONPATH=src python scripts/poisson_summary.py "poisson_d041_*" --out results/tables/d041_poisson.json` | C108 |
| Same weights, two vocabularies | `python scripts/d042_tokswap.py --out results/tables/d042_tokswap.json` | C109 |
| Figures | `bash scripts/figures.sh` (WSL) | – |

The pre-registration, its amendments and the frozen commit are in `docs/PREREG.md`; each exploratory test's design
and pass rule were recorded in `docs/DECISIONS.md` before its data. Sweeps are resumable by cell, record a manifest
per run (versions, model revisions, power cap, temperatures), and refuse to start below a 140 W power limit.

---

## 13. Conclusion

For languages a tokenizer splits finely, speculative decoding is worth deploying at low load, with a drafter that
fits the text: a copier with adaptive verification, not an English-trained learned head. It does not change how
much work each word costs. Under multi-user load the step cost leaves no spare compute for speculation, and the
drafters we built to raise acceptance lose to the cheapest one. What sets how many users a GPU can serve is the
number of tokens per word. Same-weights and English-control tests indicate that the tokenizer explains most of a
2.4–3.0× capacity difference between two small models on Dravidian text (C106, C109, C110). Teams serving these languages should
choose models by their capacity curves on their own traffic, and model builders should treat tokenizer fertility
as a serving cost.

---

## References

[1] Indic token tax, arXiv 2611.13058. https://arxiv.org/html/2611.13058
[2] Phrase-level speculative decoding on a frozen target, arXiv 2611.12464. https://arxiv.org/abs/2611.12464
[3] SPEED-Bench, arXiv 2604.09557. https://arxiv.org/abs/2604.09557
[4] DFlash, arXiv 2602.06036. https://arxiv.org/abs/2602.06036

Other works are cited inline with their links (Section 11).

---

## Appendix A. Numbers wanted (author notes; remove before submission)

Numbers this draft would use but that have no claim row yet:

- Qwen3-4B best total GPU words/s at 48 and 96 users per language (only Gemma's totals and the ratios are in C106).
- Confirmatory n-gram copier speed-ups at 8, 16 and 32 users per language on Qwen3-4B (needed for Figure 2 text).
- Measured drafter τ at 8 and 32 users for the Figure 5 overlay.
- Benchmark size per split and task (items per language), and the number of models screened in the cross-model test.
- Per-step extra cost of the head and hybrid under load from D-039 (3.9 / 3.5 ms; 3.7 / 8.3 / 10.6 ms), recorded in
  DECISIONS but not in CLAIMS.
- GPU energy per word for Gemma 4 E4B, to extend the energy argument to the tokenizer comparison.
