# IEEE conference version of Paper 1

Two-column IEEEtran (`\documentclass[conference]{IEEEtran}`, 10 pt) version of `docs/paper1/paper.md`.

| File | What |
|---|---|
| `main.tex` | Paper: abstract, 10 sections, 4 tables (booktabs), 3 pgfplots figures with hard-coded data |
| `refs.bib` | BibTeX for every `\cite` in `main.tex` (24 entries) |

## Compile on Overleaf

1. New Project, Upload Project, then upload `main.tex` and `refs.bib` (no other files are needed; the figures are
   drawn in the source).
2. Menu, Compiler: **pdfLaTeX**. Main document: `main.tex`.
3. Recompile. Overleaf runs pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX on its own.

Packages used: IEEEtran, amsmath, booktabs, graphicx, cite, url, pgfplots (`compat=1.17`), hyperref. All ship with
TeX Live on Overleaf. Locally: `latexmk -pdf main.tex`.

## Before submission

- `refs.bib`: entries carry only what the repository's sources state (link text, arXiv id, URL). Several titles are
  the link text used in our notes, not checked titles (`tokentax2026`, `phrasesd`, `speedbench`, `dflash`,
  `tokenizersfail`, `nightjar`, `dspark`, `sssd`, `paudel`, `unispec`, `dictspec`, `tokentiming`, `inplace`,
  `tejaswi`, `nepali`, `brahmic`), and most entries have no authors. Fill these from each URL.
- arXiv 2606.24937 is deliberately not cited (it is not a speculative-decoding paper); the batch-size point cites
  arXiv 2601.11580 instead.
- Claim IDs appear only in `%` comments in `main.tex`, never in the typeset text.

## Statement to claim mapping

Every number in `main.tex` maps to a row of `docs/CLAIMS.md`. "Source file of Cnn" means the value is in the table
file that row cites but not written out in the row text (see the last section).

| Where | Statement | CLAIMS row |
|---|---|---|
| Abstract, I | Qwen3 needs 4.46–7.31× English tokens (hi 4.46, ta 6.18, te 7.02, kn 6.95, ml 7.31); tokens/word en 1.26, hi 4.78, Dravidian 10.14–13.43 | C22 |
| I | Qwen3 tokenizer identical to Qwen2.5's | C34 |
| I | 14 whole Telugu characters, no multi-character Dravidian token | C29 |
| I | 63.5–80.6% byte-fragment tokens in Dravidian text, 0.02% English | C19 (update) |
| I, VIII | GPT-4 cl100k 4.80–9.01×, GPT-4o o200k 1.57–1.97×; reproduction within 0.1 | C91 |
| I | 274 J vs 2,502 J per 100 words; 2,001 vs 2,034 J per 1k tokens | C59 |
| Abstract, I | Copier about 3× on Dravidian at one user; English-trained drafters 0.96–1.56× | C52, C64 |
| II-A | 32,000-token draft vocabulary of 151,936 | C26 |
| II-C | a = 10.2 ms, b = 0.14 ms/token, e = 0.41 ms; error 8% / 11%, 90 cells, rank 0.96; a/b ≈ 73 | C80 |
| II-C | 8B refit 19.3 ms + 0.242 ms/token; holdout 20%, rank 0.78; a/b ≈ 80 | C96 |
| II-C | Break-even 1.79 at 8 users, 3.44 at 32 users (k = 8) | C111 (derived from C80) |
| III | 24,463 MiB, compute capability 12.0 | C23 |
| III | 175 W performance mode | C43 |
| III | Thermal regimes at 86–88 °C; ABBA + cool-down to 78 °C | C82, C83, C99 |
| III | Byte-identical tokenizer for Qwen3-4B/8B | C28 |
| III | 100 items × 3 repeats per confirmatory cell | C52 |
| III | Amendment replacing the sub-bf16-step near-tie rule | C49–C51 |
| III | 241 of 241 divergences at rank 2/3; plain model 48 of 120 | C50, C51 |
| Table I | All speed-ups and CIs | C52 |
| IV-A | Copier 2.46–2.59× English τ; DFlash 0.46–0.66; H2 verdicts; G1 YES | C53 |
| IV-A | 8B DFlash 0.40–0.53 | C66 |
| IV-A | G1 YES for every pair | C67 |
| IV-A | SGLang DFlash τ within 0.04 of vLLM | C57 |
| IV-A | SGLang n-gram cache: 4.70 and 3.80× unflushed, 1.22 and 0.97× flushed | C58 |
| Table II | 8B speed-ups | C64 |
| Table II | 8B τ values; H1 confirmed; thresholds 1.5 and 0.9× | C65 |
| IV-B | Baselines move 2–3% between sessions | C67 |
| IV-B | Lead-byte coverage 0.0–0.1% (English head), continuation 91–93%, Hi/Gu head 0–12.6% | C35 |
| IV-B | Oracle ceiling 1.46–1.66 / 1.61–1.75, English 3.51 at k = 3 | C39 |
| IV-B, V-D | Measured τ 1.10–1.25 (public heads) | C65 |
| IV-C | Copier 0.675 vs 0.212; DFlash 0.415 vs 0.647; H3, G2 | C55 |
| IV-C | Copier by task: QA/summarization 3.8–4.1×, chat 2.2–2.4×, translation 1.3–1.6× | C56 |
| IV-D | Sampling: copier 2.97–3.19×, DFlash 1.14–1.56×; 0.82 at 8 users | C68 |
| IV-D | Sampling-distribution test passes (fp32) | C73 |
| IV-D | Thinking: 5–7% in prompt script; contrast ×0.65 | C70, C71 |
| IV-D | Copier contrast 2.05 / 1.40 / 1.12 / 1.03 with 11.7 / 5.1 / 3.0 / 2.5 tokens per word | C72 |
| Fig. 1 | Qwen3 tokens per word | C22 |
| Fig. 1 | Gemma 4 tokens per word (1.23, 1.38, 2.35, 2.81, 3.18, 3.33) | Source file of C91 (`token_tax_tokenizers.csv`); equal to C22 ÷ C110 ratios |
| Fig. 1 | Sarvam-1 tokens per word te 2.11, ta 2.16 | C114 |
| Fig. 1 | Sarvam-1 tokens per word en 1.43, hi 1.39, kn 2.32, ml 2.83 | Source file of C91 only (see below) |
| V-A | Crossovers DFlash en 32, ta 16, te/kn/ml 8; copier en 8, Dravidian > 32; H4; DFlash 0.73 en / 0.40 ml at 32 | C54 |
| V-A | 8B at 8 users: heads 0.85–0.96×, DFlash 0.66–0.83× | C64 |
| V-A | DFlash 1.38–1.86× energy per Dravidian word at 16 users | C56 |
| V-B | k16 ×1.25 / ×0.64; suffix ×1.26 / ×0.69 | C74 |
| V-B | Cost model overstates English loss at 32 users | C80 |
| V-C | Tuned copier ×1.37 [1.33, 1.41], ×2.23, ×1.14; Triton ×1.27 at 8 users | C77 |
| V-C | ×1.21–1.45 on Qwen3-8B | C78 |
| V-C | ×1.13–2.03 on Gemma 4 E4B | C79 |
| Table III, V-D | All speed-ups, τ, hybrid ÷ copier 1.097 [1.06, 1.13] (bar 1.10), 0.86, 0.80; head ÷ copier 0.86 / 0.90 / 0.97; English-only head not trained | C89 |
| V-D | Drift up to 1.90× at 32 users; per-repeat 1.03–1.23 | C98 |
| V-E | Governor 1.07 / 0.88 / 0.80; rule 0.97 | C101 |
| V-E | Head forced off: 0.47–0.89× at 32 users; one repeat pair | C102 |
| V-F | Byte completion 2.90 → 3.89 offline | C81 |
| V-F | ~85% of Dravidian steps already drafted | C82 |
| V-F | Best version ×1.065 [1.044, 1.087], ×0.885 at 8 users; 1.10 bar | C83 |
| V-F | Text-level drafting 3.05–3.78 vs 5.55; 0.45–1.11× at 8 users; oracle 11.48 | C90 |
| V-F | Swap: 24,000 tokens; 0.39× tokens per word; chrF −3 to −13 points | C92 |
| V-F | 2.4–4.7× worse loss per character across three recipes | C93, C94 |
| VI | Gemma 1.46–1.90× vs Qwen 6.18–7.31× | C91 |
| VI | 3.72–4.31× tokens-per-word difference | C110 |
| VI-A | Controlled run: 29 items, 1,024 tokens, repeats within 1–14%; 0.60–0.85×; 1.89–2.56×; 1.15–1.75 / 1.38–2.11 / 2.36–3.80; English 0.91 / 0.85; cap 9–21% vs 0% | C99 |
| VI-A | chrF 58.3–62.5 vs 25.0–32.1; QA equal or higher for Gemma, 18 items | C100 |
| VI-B | Swap 175,669 tokens; 0.987–1.004× tokens/s; te 2.90–2.95×, hi 1.98–1.99×, en 1.03–1.05× | C109 |
| VI-B | Swapped answers worse | C92 |
| VI-B | OpenHathi 48,064 tokens, +50%; 0.957–1.008×; te 2.21–2.26× | C115 |
| VI-C, Table IV rows 2–4 | 1.02× English tokens/word; 1.35× English edge; 2.63–3.45×; 3.48–4.31×; all row values | C110 |
| Table IV row 1, VII-A | Gemma best ÷ Qwen best at 96 users 1.03 / 2.61 / 2.48 / 2.95 / 2.43 / 2.81 | C106 |
| VI-D | ρ 0.74–0.93; size ρ −0.27 to −0.61; 53–86% variance share; Tamil-LLaMA 596 vs 126 words/s, 1.79 vs 8.10 tokens per word | C114 |
| Fig. 3 | Telugu words/s (2,208, 1,089, 277, 207, 131, 126, 44); Tamil words/s Sarvam-1 2,181, Gemma 1,316, Tamil-LLaMA 596, Qwen3-4B 313; Tamil-LLaMA tokens per word | C114 |
| Fig. 3 | Tamil words/s Qwen2.5-7B 239, Qwen3-8B 149, OpenHathi 86; tokens per word for Sarvam-1, Gemma 4, OpenHathi; Qwen tokens per word | Source files of C114 (`d044_analysis.json`, `d044_tokens_per_word.json`); Qwen values also C22; Gemma also C22 ÷ C110 |
| VII-A | 84 shared cells, median 0.99, range 0.59–1.18, 10 cells > 15%, 7 of them Qwen + copier at 4–32 users | C106 |
| VII-A | 1-user 110 vs 91, 51 vs 84, 35 vs 50; Telugu 33 → 13 (Gemma 45 → 28) | C103 |
| VII-A | Gemma levels off by ~48 users; 2.43–2.95×, 2.61×, 1.03× | C106 |
| Fig. 2 | Total Telugu words/s per point, best of A0/A7 | Source file of C106 (`d041_capacity_pooled.json`); 96-user points match C106 (652.5 / 220.9 = 2.95) |
| VII-B | 39/43/40 vs 21/12/12; 58/239/76 vs 24/20/21; Dravidian-only 115 vs 23 | C107 |
| VII-C | Routing adds 1–4% | C107 |
| VII-C | Proxy overhead 0–5%; models do not fit together in 24 GB | C105 |
| VII-D | Poisson 0.5–2 req/s: ~110–155 of ~600 words/s; Gemma + copier 42.4–46.8, Qwen + copier 19.9–29.1; TTFT p90 0.23–0.32 s vs 0.09–0.11 s; Gemma plain 21.9–23.5; English Qwen fastest | C108 |
| VII-D | Poisson 4/8/12 req/s: ~207 words/s saturation; 9.6 / 4.1 / 3.4; TTFT 0.62 / 4.00 / 7.40 s; Gemma 36.4 / 28.9 / 20.6, ≤ 0.22 s, 437 words/s; English 72.1 vs 69.5, 49.4 vs 60.7 | C113 |
| IX | Same-arm drift 1.90× | C98 |
| IX | Thermal regimes | C82 |
| X | 2.4–3.0× capacity difference; tokenizer explains most | C106, C109, C110, C114, C115 |

## Numbers without an explicit CLAIMS row text

These are plotted but appear only in the source file a row cites, not in the row's text. Consider adding them to
the row text before submission:

- Fig. 1, Sarvam-1 tokens per word for en (1.43), hi (1.39), kn (2.32), ml (2.83): from
  `results/tables/token_tax_tokenizers.csv`, the source file of C91 (C91's text gives only ratios vs English).
- Fig. 1, Gemma 4 tokens per word (all six languages): same file; they also follow from C22 ÷ C110 to within 0.01.
- Fig. 3, Tamil words/s for Qwen2.5-7B (239), Qwen3-8B (149), OpenHathi-7B (86), and tokens per word for Sarvam-1
  (2.11 / 2.16), Gemma 4 (2.81 / 2.35) and OpenHathi-7B (19.59 / 10.93): `results/tables/d044_analysis.json` and
  `results/tables/d044_tokens_per_word.json`, the source files of C114.
- Fig. 2, all points except the 96-user ratio: `results/tables/d041_capacity_pooled.json`, the source file of C106.
  The Gemma best value at 48 users in the file is 610.5; C106's text says 611.

Superseded rows (C95, C97, C104) are not used.
