# Paper 1 outline (draft, 2026-12-01)

**Working title:** *Speculation refunds latency, not compute: the token tax under multi-user LLM serving*

**One-sentence claim.** For languages that a tokenizer splits into many tokens, speculative decoding recovers
single-user latency but not GPU capacity. Under multi-user load, the tokenizer sets how many users a GPU can
serve, and choosing the model by tokenizer saves more GPUs than any drafter we built or tested.

**Audience.** Inference and serving engineers (vLLM/SGLang users, platform teams sizing GPU fleets), and
multilingual NLP researchers. Venue options: a systems-for-ML workshop (MLSys / EMNLP industry track /
ACL SRW), then arXiv.

## Sections and evidence

| § | Content | Evidence (CLAIMS rows) | Status |
|---|---|---|---|
| 1 | Introduction: Indian languages cost 4–7× the tokens of English; the usual fix is speculative decoding; we show where it stops working and what to do instead | C19, C22, C29 token tax and fragmentation, C91 taxcheck | ready |
| 2 | Background: speculative decoding, adaptive verification, step-cost model; token tax and fragmentation | C80, C96 | ready |
| 3 | Setup: IndicSpec-Bench (6 languages, parallel content), harness, one RTX 5090 laptop GPU, vLLM 0.34 + SGLang cross-check, pre-registration | PREREG, D-014/D-018 | ready |
| 4 | Drafters on high-fertility text: ranking flips with language; copier wins Dravidian; English-trained heads cannot draft letter fragments (character-start coverage, oracle ceiling) | C52–C67, speccheck | ready (confirmatory) |
| 5 | Load decides: break-even acceptance rises with batch size; DFlash and our heads lose under load; hybrid and governor fail; carrying a head costs speed even when it is idle | C56, C86–C89, C101, C102 | ready |
| 6 | Tokenizer vs speculation: Gemma 4 E4B plain beats Qwen3-4B + best drafter from 16–32 users; better translations; no truncation | C99, C100, C103, C106, C109, C110 | ready (two passes, six languages; same-model tokenizer test; English control) |
| 7 | Capacity: users per GPU at a per-user speed target; saturated throughput 2.4–3.0× on Dravidian; calculator with GPU-count ranges; routing between models adds 1–4%; light Poisson arrivals | C103–C108 | ready (GPU counts as ranges, C107) |
| 8 | What we tried that did not work (and why): byte completion, text-level drafting, vocabulary swap | C81–C85, C90, C92–C94 | ready |
| 9 | Limitations: one consumer GPU; model comparison mitigated by the same-model vocabulary swap and English control (C109, C110), 17-model test as support; the swap's quality loss; closed-loop + Poisson only; automatic quality metrics | C60–C63, C72 | ready |
| 10 | Practical guidance: a decision list for serving non-English traffic (measure fertility → pick model by capacity curves → copier for low load → no learned head under load) | all | to write |

## Figures

1. Token tax and fragmentation per language (exists: `docs/assets/token-tax-*.svg`).
2. Speed-up vs users per drafter and language (from the confirmatory sweep).
3. Capacity curves: per-user words/s vs users, Qwen3-4B ± copier vs Gemma 4 ± copier, per language (D-040/D-041).
4. GPUs needed vs per-user speed target for a traffic mix (calculator).
5. Break-even acceptance vs batch size from the step-cost model, with measured drafters overlaid.

## Wording rules (from the audit)

- "report items reused for exploratory tests", not "held-out", for D-032/D-034/D-035 numbers.
- 1.097× (bar 1.10), not 1.10×.
- The step-cost scale a/b is fitted, not a measured crossover; laptop-specific.
- "Gemma 4 E4B vs Qwen3-4B" is a model comparison; the tokenizer effect is isolated separately by the same-model
  vocabulary swap (C109) and the English control (C110). Say "explains most", not "all".
- Every number cites a CLAIMS row; exploratory results are labelled exploratory.
