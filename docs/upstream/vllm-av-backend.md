# [Feature]: choose an attention backend that supports adaptive verification automatically

**Draft, not posted.** Target: vllm-project/vllm, feature request.

## What happens today

With `enable_adaptive_verification: true` in the speculative config, vLLM 0.34.0 on an RTX 5090 Laptop GPU
(sm_120, where FlashAttention 2 is the default backend) refuses to start:

```
Adaptive verification replays decode cudagraphs whose per-request query lengths vary up to 25, but
FlashAttentionBackend allows none. Pass enable_adaptive_verification=false in the speculative config,
or use a backend tha[t ...]
```

The message is clear, and `--attention-backend TRITON_ATTN` fixes it. But the default configuration fails, and
the fix is not in the speculative decoding docs, so users on consumer Blackwell GPUs hit it first.

## Proposal

When adaptive verification is enabled and the auto-selected backend cannot replay variable-length decode
graphs, select the first compatible backend (e.g. Triton) with a log line, instead of failing; or, at minimum,
mention the backend requirement on the speculative decoding / suffix decoding docs pages.

## Evidence (exploratory)

- Configuration that works: `{"method": "suffix", "num_speculative_tokens": 24,
  "suffix_decoding_max_cached_requests": 0, "enable_adaptive_verification": true}` with
  `--attention-backend TRITON_ATTN`, vLLM 0.34.0, Qwen3-4B/8B and Gemma 4 E4B, bf16.
- Backend effect alone (n-gram k=8, Triton vs FlashAttention, Qwen3-4B): ×1.07 / ×1.27 / ×1.03 at 1 / 8 / 32
  users on Dravidian text, ×0.99 on English at one user, so switching does not cost speed.
- Source: github.com/pratx1906/indicspec, claims C77-C79, decision D-032.
