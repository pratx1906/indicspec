# IEEE conference version of Paper 1

Two-column IEEEtran (`\documentclass[conference]{IEEEtran}`, 10 pt). Rewritten on 2026-12-02 according to
`../REVIEW_PANEL_2026-12-02.md` and `../GO_NO_GO_2026-12-02.md` ("Plan if GO / Must do", objections 1–7, D-045 update).
Long-form source: `../paper.md` (not yet updated to this framing).

**Title:** *Under Load, the Tokenizer Beats the Drafter: Serving Indian Languages with Speculative Decoding*

| File | What |
|---|---|
| `main.tex` | Paper: abstract, 7 sections, 4 tables (booktabs), 3 pgfplots figures with hard-coded data. About 5,100 words of prose plus about 300 words of captions |
| `refs.bib` | BibTeX for every `\cite` in `main.tex` (20 entries) |

## Compile on Overleaf

1. New Project, Upload Project, then upload `main.tex` and `refs.bib`. No other files are needed, because the
   figures are drawn in the source.
2. Menu, Compiler: **pdfLaTeX**. Main document: `main.tex`.
3. Recompile. Overleaf runs pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX on its own.

Packages: IEEEtran, amsmath, booktabs, graphicx, cite, url, pgfplots (`compat=1.17`), hyperref. Locally:
`latexmk -pdf main.tex`. LaTeX was not available when this was written, so the source has not been compiled yet.

## What changed from the previous IEEE draft

- New title and framing. The slogan "speculation refunds latency, not compute" is gone. The corrected claim:
  speculation recovers part of the token tax (the copier still gives Qwen3-4B 1.37–1.57× at 96 users), a
  lower-fertility model recovers 2.4–3×, drafting cannot close the gap, and the two stack at light and moderate load.
- Three central results: (1) pruned EAGLE-3 vocabularies (confirmatory); (2) speculation's shrinking contribution, the
  trained head, hybrid and governor, and the idle-head cost; (3) model choice by fertility (capacity, same-weights swaps
  in two families, seven models in two passes with wide intervals, Poisson first-token latency).
- Words/s = tokens/s ÷ tokens per word is stated as an identity in the setup, not as a finding. The old §II-D "floor"
  argument is removed. The step-cost model now carries its caveats (lower bound, laptop-specific, 8B holdout 20%,
  C90 over-projection).
- English control fixed: Gemma's lead after the English control (2.63–3.45×) is *smaller* than its tokens-per-word
  advantage (3.48–4.31×). The paper now says the tokenizer difference accounts for the whole gap and more, and notes
  the mixed units.
- New statements: the tokenizer's variance share falls with load (0.74–0.84 → 0.53–0.67); English ρ 0.09–0.17; tokens/s
  differs across runs with prompt length (1,798 vs 3,157), so tokens/s is compared only within a run; C116 two-pass
  reproduction and bootstrap intervals (Telugu reaches zero); Llama-2 KV-bound and Sarvam-1 base-model caveats.
- Small fixes: τ is "tokens produced per verification step"; Kannada "without a drafter" is 2.42; C113 ran 125 requests
  per cell, not the designed 192; the two swaps use different tokens-per-word sources (C109 vs C115); the 4.15 vs
  1.10–1.25 comparison is flagged as different targets and draft lengths; C102 per-repeat spread is stated.
- G3 is reported: not evaluated in its pre-registered form. All built drafters are exploratory.
- Fig. 2 now shows four Telugu curves (Gemma 4 E4B plain and + copier, Qwen3-4B plain and + copier). This makes the
  copier's 1.57× gain on Qwen3-4B at 96 users visible, along with Gemma's lead.
- Table IV gains a row "Gemma plain ÷ Qwen + copier". The old Table IV row "best" is kept.
- Calculator and router moved to a short "Tooling" paragraph. Cut: SGLang n-gram cache, sampling robustness, energy
  per 16-user word, k16/suffix details, text-level replay numbers, light-Poisson TTFT, routing subsection.
- Related work: added Petrov et al. 2023, Ahia et al. 2023, SuffixDecoding, Liu et al. (2601.11580), Sandler et al.,
  modular tokenizers (2609.15528), lifecycle-optimal tokenization (2608.11361), EAGLE-3, Leviathan et al. 2023. It
  also contrasts arXiv 2611.12464 directly. arXiv 2606.24937 is deliberately not cited.
- Dropped refs no longer cited: hydra, magicdec, dspark, sssd, unispec, dictspec, sarvamhead, tokentiming,
  tokenizersfail, tokentaxpkg, nepali, brahmic.

## Before submission (open items)

- Recompute translation quality with sacreBLEU chrF++ (Must-do 3 of GO_NO_GO). The paper still uses the in-house chrF
  (C100) and says so.
- Compile on Overleaf and check float placement. The page count is about 6 pages of body plus references, with the
  wide Table I at the top of a page.
- Add a CLAIMS row for the numbers listed under "Numbers without a CLAIMS row" below.

## References: verification status

All arXiv titles and author lists in `refs.bib` were checked on the arXiv abstract pages (2026-12-02), except these:

- `illusion` (2601.11580): authors and title come from `../NOVELTY_2026-12-02.md`. The MLSys 2026 venue comes from
  `docs/PROJECT_BRIEF.md` §14.2. The abstract page was not fetched in this pass.
- `leviathan2023`: authors and title come from `docs/PROJECT_BRIEF.md` §14.7. ICML 2023 is from memory; the abstract
  page was not fetched.
- `tokentax2026`: the arXiv page shows "Measuring Tokenizer. Disparity" (with a stray period). The bib reads
  "Measuring Tokenizer Disparity"; confirm against the PDF.
- `smartspec` (2406.14066): the current arXiv title is **TurboSpec**, and earlier versions were titled SmartSpec (that
  name is used in our notes). The paper says "TurboSpec (formerly SmartSpec)". Confirm that the earlier-title
  statement is right.
- `ahia2023`: the arXiv page lists no venue. EMNLP 2023 is believed but not checked, so it is omitted.
- `eagle3`: the arXiv page lists no venue, so none is given.
- `switchx`: a Hugging Face model card (self-reported). Its title comes from `docs/PROJECT_BRIEF.md` §14.1.

## Statement → CLAIMS mapping

Claim IDs appear only in `%` comments in `main.tex`, never in the typeset text. "Source file of Cnn" means the value
is in the table file that row cites but not written in the row text.

| Where | Statement | Source |
|---|---|---|
| Abstract, I | 4.46–7.31× English tokens (hi 4.46, ta 6.18, te 7.02, kn 6.95, ml 7.31); tokens/word en 1.26, hi 4.78, Dravidian 10.14–13.43 | C22 |
| I | 14 whole Telugu characters, no multi-character Dravidian token | C29 |
| I | 63.5–80.6% byte-fragment tokens, 0.02% English | C19 (update) |
| I | 274 J vs 2,502 J per 100 words; energy per token almost the same | C59 |
| Abstract, III | Public heads produce 1.10–1.25 tokens per step on Dravidian; no speed-up | C64, C65 |
| II-A | 32,000 of 151,936 tokens | C26 |
| II-B | a = 10.2 ms, b = 0.14 ms, e = 0.41 ms; error 8% / 11%, 90 cells | C80 |
| II-B | Break-even 1.79 (8 users), 3.44 (32 users), k = 8; lower bound | C111 |
| II-B | 8B refit 20% holdout | C96 |
| II-B | Cost model over-projected the copier at 8 users, 3.81 vs 2.88 | C90 |
| II-C | 24,463 MiB, compute capability 12.0; 175 W | C23, C43 |
| II-C | Thermal regimes 86–88 °C; ABBA + cool-down to 78 °C | C82, C99 |
| II-C | Byte-identical Qwen3-4B/8B tokenizer | C28 |
| II-C | Qwen3-4B Telugu at 64 users: 1,798 tok/s (prompts up to 3,840 tokens) vs 3,157 (prompts ≤ 800) | **Source files only:** `results/tables/d042_tokswap.json` (te, 64 users, orig_tok_s) and `results/tables/d044_analysis.json` (qwen3-4b te 64: 3,156.9); figures from GO_NO_GO objection 5 |
| II-C | 100 items × 3 repeats; amendments; 241 divergences, 48 of 120 | C52, C49–C51 |
| II-C | G3 definition (lower CI > 1.05 at one user, ≥ 3 of 4 Dravidian languages) | `docs/PREREG.md` §4 |
| II-C | G3 not evaluated as pre-registered | No CLAIMS row. A search of `docs/` (DECISIONS, REPORT, TECHNICAL) finds no G3 evaluation |
| Table I | All speed-ups and CIs | C52 |
| III | Copier 2.46–2.59× its English τ; DFlash 0.46–0.66; H2 verdicts; G1 YES | C53 |
| III | 8B DFlash 0.40–0.53 | C66 |
| III | G1 YES for every pair; baselines move 2–3% | C67 |
| III | SGLang DFlash τ within 0.04 of vLLM | C57 |
| Table II | 8B speed-ups | C64 |
| Table II, III | τ values; H1 confirmed; thresholds 1.5 and 0.9× | C65 |
| III | Lead-byte coverage 0.0–0.1% / continuation 91–93%; Hi/Gu head 0–12.6% | C35 |
| III | Oracle ceiling 1.46–1.66 / 1.61–1.75; English 3.51 at k = 3 | C39 |
| III | SPEED-Bench ~22% of multilingual tokens outside a pruned vocabulary | C11 (external, SPEED-Bench §8.2) |
| III | Copier 0.675 vs 0.212; DFlash 0.415 vs 0.647; H3; G2 NO | C55 |
| III | Copier contrast 2.05 / 1.40 / 1.12 / 1.03 with 11.7 / 5.1 / 3.0 / 2.5 tokens per word | C72 |
| III | Thinking: 5–7% in prompt script; contrast ×0.65 | C70, C71 |
| Fig. 1 | Qwen3 tokens per word | C22 |
| Fig. 1 | Gemma 4 and Sarvam-1 tokens per word | Source file of C91 (`results/tables/token_tax_tokenizers.csv`); Sarvam-1 te/ta also in C114 |
| IV-A | Crossovers: DFlash en 32, ta 16, te/kn/ml 8; copier en 8, Dravidian > 32; H4; 0.73 / 0.40 at 32 users | C54 |
| IV-A | 8B at 8 users: heads 0.85–0.96×, DFlash 0.66–0.83× | C64 |
| IV-A | k16 ×1.25 at 1 user, ×0.64 at 32 | C74 |
| IV-A | Tuned copier ×1.37 [1.33, 1.41] / ×2.23 / ×1.14; Triton ×1.27 | C77 |
| IV-A | ×1.21–1.45 on Qwen3-8B; ×1.13–2.03 on Gemma 4 E4B | C78, C79 |
| Table III, IV-B, Abstract | Speed-ups, τ 5.61 / 4.15 / 6.28; hybrid ÷ copier 1.097 [1.06, 1.13], 0.86, 0.80; head ÷ copier 0.86 / 0.90 / 0.97 | C89 |
| IV-B | Drift up to 1.90×; per-repeat 1.03–1.23 | C98 |
| IV-C | Governor 1.07 / 0.88 / 0.80; rule 0.97 | C101 |
| IV-C | Head forced off: 0.47–0.89× at 32 users; spread 0.39–1.41; one repeat pair | C102 |
| IV-D | Byte completion ×1.065 [1.044, 1.087]; 1.10 bar; ~85% of Dravidian steps | C82, C83 |
| IV-D | Text-level drafting short of the copier offline | C90 |
| IV-D | Swap 24,000 tokens; 0.39×; loss 2.4–4.7× | C92, C93, C94 |
| V | Gemma 1.46–1.90× vs Qwen 6.18–7.31× English tokens | C91 |
| V-A | Controlled run: 29 items, 1,024 tokens, repeats 1–14%; 0.60–0.85×; 1.89–2.56×; cap 9–21% vs 0% | C99 |
| V-A | chrF 58.3–62.5 vs 25.0–32.1; QA 18 items | C100 |
| V-B | 84 shared cells, median 0.99, range 0.59–1.18, 10 cells > 15%, 7 of them Qwen + copier | C106 |
| V-B, Abstract, Conclusion | **Copier gain on Qwen3-4B at 96 users: 1.37–1.57× (en 1,083 vs 791 = 1.37, hi 407 vs 296 = 1.38, ta 246 vs 159 = 1.55, te 221 vs 140 = 1.57, kn 206 vs 141 = 1.47, ml 179 vs 118 = 1.52)** | **New, no CLAIMS row:** `results/tables/d041_capacity_pooled.json` (qwen3-4b A7 / A0 total_wps at 96 users); also in GO_NO_GO objection 1 |
| V-B, Abstract, Table IV row 2 | **Gemma plain ÷ Qwen + copier at 96 users: en 0.99, hi 2.61, ta 2.48, te 2.95, kn 2.42, ml 2.81** | **New, no CLAIMS row:** same file (gemma A0 / qwen3-4b A7). Differs from C106's best ÷ best only for kn (2.42 vs 2.43) and en (0.99 vs 1.03) |
| V-B | **Gemma on Telugu at 96 users: plain 652 vs + copier 523; the copier stops paying by 48 users (610 vs 566)** | **New, no CLAIMS row:** same file; C106 gives Gemma best te 653 at 96 users |
| Table IV row 1 | Best ÷ best 1.03 / 2.61 / 2.48 / 2.95 / 2.43 / 2.81 | C106 |
| Fig. 2 | All Telugu points, four systems | Source file of C106 (`d041_capacity_pooled.json`) |
| V-C | Qwen swap 175,669 tokens; 0.987–1.004×; te 2.90–2.95× | C109 (tokens per word from C92) |
| V-C | +16% vocabulary | Derived: 175,669 / 151,936 = 1.156 (C109, C26) |
| V-C | Qwen swap trained rows + rank-16 adapters | C92 |
| V-C | OpenHathi 48,064 tokens, +50%; 0.957–1.008×; te 2.21–2.26×; tokens per word from the HF tokenizer on FLORES | C115 |
| V-C | 7–10% slowdown on devices at batch one (In-Place Tokenizer Expansion) | `../NOVELTY_2026-12-02.md` (external) |
| V-D, Table IV rows 3–5 | 1.02× English tokens/word; 1.35× English edge; 2.63–3.45×; 3.48–4.31×; all row values | C110 |
| Abstract, Conclusion | 3.5–4.3× fewer tokens per Indian-language word (Gemma vs Qwen3) | C110 (3.48–4.31, rounded) |
| V-E | Seven models; ρ 0.74–0.93; size ρ −0.27 to −0.61; Tamil-LLaMA 596 vs 126 words/s, 1,070 vs 1,018 tok/s, 1.79 vs 8.10 tokens/word | C114 |
| V-E | Pass ratio median 1.01, range 0.95–1.18; ρ identical across passes; bootstrap lower bounds hi 0.37–0.64, ta 0.09–0.40, te −0.12–0.42; Telugu reaches zero at 32/64 users | C116 |
| V-E | **Tokenizer variance share 0.74–0.84 at 1 user, 0.53–0.67 at 64 users** | Source files of C114/C116 (`d044_analysis.json` variance_split; `d045_two_pass.json` tokenizer_share_pass1_pass2). C114 text gives only the 0.53–0.86 range |
| V-E | **English ρ 0.09–0.17** | Source file of C114 (`d044_analysis.json` rank_correlations, en) |
| Fig. 3 | Telugu and Tamil words/s and tokens per word | C114 and its source files (`d044_analysis.json`, `d044_tokens_per_word.json`), pass 1 |
| V-F | Light Poisson: Gemma + copier 42.4–46.8 vs plain 21.9–23.5 words/s | C108 |
| V-F, Abstract | 4/8/12 req/s: 125 requests per cell (192 designed); ~207 words/s; 9.6 / 4.1 / 3.4; TTFT 0.62 / 4.00 / 7.40 s; Gemma 36.4 / 28.9 / 20.6, ≤ 0.22 s, 437 words/s; English 72.1 vs 69.5, 49.4 vs 60.7 | C113 |
| V-G | Calculator 58–239 GPUs at 15 words/s; routing adds 1–4% | C107 |
| V-G | Proxy overhead 0–5% | C105 |
| VI | Reproduction of the token-tax figures within 0.1 | C91 |
| VII | Drift 1.90× | C98 |

## Numbers without a CLAIMS row (proposed rows)

These come from committed result tables but are not written in any CLAIMS row text. Suggested new rows:

1. *Exploratory (D-041 pooled) copier gain on Qwen3-4B at 96 users, A7 / A0 total GPU words/s: en 1.37 (1,083 vs 791),
   hi 1.38 (407 vs 296), ta 1.55 (246 vs 159), te 1.57 (221 vs 140), kn 1.47 (206 vs 141), ml 1.52 (179 vs 118).
   Gemma 4 E4B plain / Qwen3-4B + copier: en 0.99, hi 2.61, ta 2.48, te 2.95, kn 2.42, ml 2.81. Gemma Telugu at 48 / 96
   users: plain 610 / 652, copier 566 / 523.* Source: `results/tables/d041_capacity_pooled.json`.
2. *Exploratory (D-044/D-045) tokenizer variance share by load: 1 user hi 0.74, ta 0.84, te 0.83; 64 users hi 0.53,
   ta 0.67 (pass 2 0.68), te 0.63. English ρ with 1 / tokens per word 0.09–0.17.* Source: `d044_analysis.json`,
   `d045_two_pass.json`.
3. *Cross-run tokens/s: Qwen3-4B Telugu at 64 users 1,798 tok/s in D-042 (uncapped prompts) vs 3,157 in D-044
   (prompts ≤ 800 Qwen tokens).* Source: `d042_tokswap.json`, `d044_analysis.json`.
4. Fig. 1 Gemma 4 and Sarvam-1 tokens per word: source file of C91 only.

Superseded rows (C95, C97, C104) are not used.

| Our head covers 100% of Dravidian character starts, ceiling 3.98–3.99 vs public heads 0–6.2% / 1.45–1.74 (related work, AdaSpec paragraph) | C118 |
