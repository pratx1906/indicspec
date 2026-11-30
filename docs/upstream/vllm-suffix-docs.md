# Docs PR draft: suffix decoding for high-fertility scripts

**Draft, not posted.** Target: vLLM docs, `features/speculative_decoding/suffix` (new subsection).

## Proposed text

### Languages whose text costs many tokens

Some tokenizers split non-Latin scripts into many small pieces: Qwen3 uses about 10-13 tokens per word for
Tamil, Telugu, Kannada and Malayalam (1.3 for English), and most of those tokens are fragments of a single
character. Those fragments repeat, so copying drafters do unusually well, while pruned-vocabulary EAGLE-3 heads
can barely draft such text at all.

Measured on Qwen3-4B (vLLM 0.34.0, one RTX 5090 Laptop GPU, 50 prompts per language):

- Suffix decoding with adaptive verification is about 1.37× faster than the n-gram drafter (k=8) at one user and
  stays ahead at 8 and 32 users on these languages, without slowing English down.
- Recommended configuration:
  `{"method": "suffix", "num_speculative_tokens": 24, "suffix_decoding_max_cached_requests": 0,
  "enable_adaptive_verification": true}`; on GPUs whose default attention backend cannot replay
  variable-length decode graphs (e.g. sm_120), add `--attention-backend TRITON_ATTN`.
- Gains shrink as load grows (speculation trades spare compute for fewer steps), so measure at your real load.

Source: github.com/pratx1906/indicspec (claims C77-C79, C89).

## Notes for the PR

Numbers are exploratory (single laptop GPU); the PR should present them as an example, not a guarantee.
