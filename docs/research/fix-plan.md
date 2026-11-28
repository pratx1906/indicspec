# Step 3 plan: building fixes for Indian-language speculative decoding

*Draft for the owner's approval, 29 November 2026. Nothing here has been run. Sources were found by an
independent research agent (47 sources, 45 fetched and checked) and the key ones were re-checked
separately. "Verified" means the page was opened and supports the statement.*

## 1. What the research says

### The problem is real and partly known

| Source | What it shows | Status |
|---|---|---|
| Naidu, *Phrase-Level Speculative Decoding on a Frozen Target*, arXiv [2611.12464](https://arxiv.org/abs/2611.12464) | A head drafting into **Sarvam's Indic vocabulary** for Qwen3-4B reached 1.82× Telugu, 1.49× Kannada, 1.29× Hindi. Reported as a development-history item; the author says Qwen3 Indic results are "largely unrun". Greedy only. | Verified (quote re-checked) |
| Abramovich et al. (NVIDIA), *SPEED-Bench*, arXiv [2604.09557](https://arxiv.org/abs/2604.09557) | EAGLE-3's 32k pruned vocabulary hurts the long tail; multilingual output is among the most affected. The "22% of tokens missing" figure could not be confirmed word for word. | Partly verified |
| Paudel et al., *Speculative Decoding and the Curse of Multilinguality*, arXiv [2605.30580](https://arxiv.org/abs/2605.30580) | Drafters do worse on low-resource languages; cheap n-gram drafts give moderate gains. | Verified |
| Syvokon, *Dictionary-Based Speculative Decoding for Non-Latin-Script Languages* (DictSpec), UNLP 2026, [aclanthology](https://aclanthology.org/2026.unlp-1.15/) | An offline n-gram dictionary helps high-fertility scripts (Ukrainian, Crimean Tatar), up to 1.76×. | Verified |
| Regmi et al., *Vowel Signs Are Not Letters*, arXiv [2608.26449](https://arxiv.org/abs/2608.26449) | GPT-2-style pre-tokenizers split abugida words at every vowel sign, a hard floor on token count. Explains part of our token tax. | Verified (quote re-checked) |

### Tools that make a lossless fix possible

| Source | Relevance | Status |
|---|---|---|
| Timor et al., *Lossless Speculative Decoding Algorithms for Heterogeneous Vocabularies*, ICML 2025 oral, arXiv [2502.05202](https://arxiv.org/abs/2502.05202) | A drafter with a **different tokenizer** can be verified by the target without changing its output. In Hugging Face Transformers since 2024–25. | Verified (abstract re-checked) |
| Korat et al., *Universal Assisted Generation*, [HF blog](https://huggingface.co/blog/universal_assisted_generation) | Zero-code way to test any drafter/tokenizer pair (`assistant_tokenizer=`). | Verified |
| Oliaro et al., *SuffixDecoding*, arXiv [2411.04975](https://arxiv.org/abs/2411.04975) | Suffix-tree drafter, built into vLLM 0.34 as `method: suffix`. **Not yet tested in this project.** | Verified + present in installed vLLM |
| Goddard & Fernandes Neto, *Tokenizer Transplantation via Orthogonal Matching Pursuit*, arXiv [2506.06607](https://arxiv.org/abs/2506.06607) | Best training-free way to add new tokens to an existing model. | Verified |
| Minixhofer et al., *Universal Cross-Tokenizer Distillation*, NeurIPS 2025, arXiv [2503.20083](https://arxiv.org/abs/2503.20083) | Training loss for a drafter with a different tokenizer. | Verified |
| Benki et al., *In-Place Indic Tokenizer Expansion of Nemotron-3-Nano*, arXiv [2610.15373](https://arxiv.org/abs/2610.15373) | Changing a big model's own tokenizer for Indic needed **1.27 trillion** training tokens and still lost 3.4 MMLU points. | Verified |
| Engine plug-in hooks | vLLM 0.34 `register_speculative_method` and SGLang 0.5.23 `register_algorithm` exist in the installed packages, so drafters can be added **without patching the engines**. | Checked locally |

## 2. Your idea, evaluated independently

**Idea:** combine a strong reasoning model (Qwen3 or Gemma) with the best Indian-language tokenizer as a
separate layer, to make speculative decoding much faster for South Indian languages.

- **The core intuition is right.** The tokenizer is the lever: Qwen3 runs 11.7 times per Dravidian word,
  Sarvam-1 and Gemma 4 about 2.5–3 times (C60, C72). Converting text to tokens is not itself slow (under a
  millisecond); the cost is how many times the big model has to run.
- **Best form: put the Indian tokenizer on the drafter, not on Qwen.** A small drafter that thinks in whole
  Indian words proposes several words at once; its words are turned back into Qwen tokens and Qwen checks
  them. Qwen's answer stays exactly the same (proven method, Timor et al.). The drafter's mistakes only cost
  speed, never quality.
- **Changing Qwen's own tokenizer** would remove the token tax everywhere (also memory and heavy load), but it
  changes Qwen's answers and needs vastly more training than one laptop can do (Nemotron: 1.27T tokens). Not
  credible in two weeks; possible later as a separate quality-versus-speed study.
- **"Reason in English with Qwen, then translate"** could be the biggest product speed-up (Qwen3 already
  reasons in English), but it changes the output, so it is a separate, exploratory quality study.
- **Not new by itself:** cross-tokenizer drafting and a Sarvam-vocabulary drafter for Qwen3-4B are already
  published. What would be new: an **in-family** Qwen drafter with added Indian tokens, running **inside vLLM
  and SGLang**, on **all four Dravidian languages and 8B**, **under load**, with the mechanism measured.
- **Honest expectation:** it must beat the free n-gram copier (~3× on Dravidian QA/summarisation). It most
  likely wins on chat and translation (copier only 1.3–2.4× there), and like DFlash it will fade at high load.
  A one-day zero-code test decides whether it is worth building.

## 3. Proposed fixes (ranked)

Each would be registered as a dated decision with its pass rule **before** its data, as for every earlier
study. All are exploratory (not pre-registered confirmatory tests).

| # | Fix | Why it should work | New vs prior work | Test and pass rule | Effort / risk |
|---|---|---|---|---|---|
| **P0** | **Finish the correctness proof**: feed known distributions straight into vLLM's rejection sampler (no model numerics) | Removes bf16 noise that made the end-to-end test hard to read | Standard practice, needed for the brief | Millions of draws match the target distribution (chi-square / TV within sampling error) for n-gram, EAGLE-3 and DFlash paths | ½ day / low |
| **P1** | **Word-aware lookup drafter**, plus two free checks first: vLLM `suffix`, and a longer n-gram window | Our copier looks back only 2–5 Qwen tokens, under half a Dravidian word, so it matches the wrong places | Prompt lookup, SuffixDecoding and DictSpec exist; keying on whole words for an under-merged tokenizer, on Dravidian text, under load, is new | Score variants offline on existing logs (minutes), then a plug-in for vLLM and SGLang. Pass: ≥10% more speed than today's copier on Dravidian at 1 user (CI), no loss at 32 users, English not worse | 4–6 days / low |
| **P2** | **Your idea in its best form**: Qwen3-0.6B drafter with added Indian tokens, verified losslessly by Qwen3-4B/8B | ~4.5× fewer drafter steps per Qwen token; same family means it agrees with Qwen more often | Published: cross-tokenizer methods, Sarvam-vocabulary head. New: in-family extended drafter, in production engines, Tamil/Malayalam, 8B, load | **Day 1 go/no-go:** zero-code test of word agreement with Qwen; continue only if ≥25%. Then build and serve. Pass: beats the best of {copier, DFlash} by ≥10% on Dravidian chat + translation, and beats the same drafter without added tokens (proves the tokenizer is the cause) | 8–10 days / high (stage gate limits loss to a day) |
| **P3** | **Patch the EAGLE-3 vocabulary**: add the few hundred missing character-start tokens to the existing heads | The collapse (τ ≈ 1.15) is caused exactly by those missing ids (C39) | No published script-aware patch found | Compare against a control that adds the same number of random ids. Pass: Dravidian τ > 1.5 with CI, beats the control, English within 3%. Runs on both engines unchanged | 4–6 days / medium. Expected τ 1.4–2.0: fixes the collapse, likely still below the copier |
| P4 | Block broken half-characters in DFlash drafts (UTF-8 validity mask) | Every invalid draft is a guaranteed rejection | Narrow novelty | First measure how many DFlash rejections are invalid; stop if under 10% | 3–5 days / high |
| P5 | Same-tokenizer small drafter (Qwen3-0.6B as is) | Control needed to credit P2's gain to the tokenizer | Baseline | Descriptive | 1–3 days / low |
| P6 | Pick the drafter per language and load | Crossovers differ by language (C54) | Low novelty, practical | Speed over a mixed workload | 3–4 days / low |
| P7 | English reasoning + IndicTrans2 rendering | Very few tokens per word | Not lossless; quality study | Words/s vs chrF/COMET + native check | 2–3 days / quality risk |

**Suggested order (about 2 weeks):** P0 → P1 offline scoring and free checks (days 1–2) → P2 day-1 go/no-go
and P5 (days 2–4) → P3 alongside the P1 plug-ins (days 4–9) → P2 build only if it passed the gate → P4 if time
allows. Every step is reported to you before the next GPU block; nothing is pushed without your OK.

## 4. Models and engines covered

- Targets: Qwen3-4B and Qwen3-8B (main), Gemma 4 E4B and Sarvam-1 as tokenizer controls for P1.
- Engines: vLLM 0.34 (primary) and SGLang 0.5.23 for P1 and P3 through their plug-in hooks; P2 starts on
  vLLM only.
- Loads: 1, 8 and 32 users for P1; 1–8 for P2/P3.

## 5. Risks and open questions

- Word agreement between drafters and Qwen is unknown until P2's day-1 test.
- vLLM's custom-drafter interface is marked experimental.
- Licences: check Sarvam-1 and Gemma terms before releasing any derived drafter (Qwen3-0.6B is Apache-2.0).
- About half of thinking-mode output is English, so Indian-language drafters help only the answer part there.
