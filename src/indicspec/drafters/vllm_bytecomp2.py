"""vLLM 0.34 plug-in: byte-completion drafter B2, the D-034 redesign (arm A10).

Same as B1 (``vllm_bytecomp``: vLLM's suffix drafter with adaptive verification, plus a successor
chain from a plain-text table for requests the suffix drafter leaves without a draft), with the
three changes the B1 diagnosis calls for:

1. **Script gate.** The fallback runs only when the recent context (majority of the last 8 tokens)
   is in a script listed in ``gate`` (default Devanagari and Dravidian). English contexts, where
   B1's fallback confidences were 5x too high, keep the suffix drafter's behaviour unchanged.
2. **Smoothed table.** Built with ``bytecomp_table --alpha``: p = n_top / (n_total + alpha), so a
   context seen twice no longer reports certainty.
3. **Per-script confidence scale.** ``scale`` = {group: factor} multiplies the reported confidences,
   set from the engine's own measured acceptance on the tuning split (the D-034 diagnostic), so that
   adaptive verification ranks fallback drafts by what they actually achieve in the engine.

Config::

    {"method": "bytecomp2_suffix", "num_speculative_tokens": 24,
     "suffix_decoding_max_cached_requests": 0, "enable_adaptive_verification": true,
     "speculator_options": {"table": "/abs/bytecomp_qwen3-4b_a2.npz", "chain": 8,
                            "gate": ["devanagari", "dravidian"],
                            "scale": {"devanagari": 1.0, "dravidian": 1.0}}}
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

from indicspec.drafters.vllm_bytecomp import BytecompSuffixConfig, BytecompSuffixSpeculator
from indicspec.tokens.script import GROUPS

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState


class Bytecomp2SuffixConfig(BytecompSuffixConfig):
    speculator_class = "indicspec.drafters.vllm_bytecomp2.Bytecomp2SuffixSpeculator"


@triton.jit
def _bytecomp2_fill_kernel(
    token_ids_ptr,
    token_ids_stride,
    idx_mapping_ptr,
    total_len_ptr,
    num_sampled_ptr,
    num_valid_ptr,
    drafts_ptr,
    conf_ptr,
    k2_ptr,
    n2_ptr,
    p2_ptr,
    n1_ptr,
    p1_ptr,
    flags_ptr,
    gate_ptr,  # float32 [3]: 1 if the fallback may run for that script group
    scale_ptr,  # float32 [3]: confidence multiplier per script group
    V,
    M,
    NF,
    K: tl.constexpr,
    CHAIN: tl.constexpr,
    LOG2M: tl.constexpr,
    WINDOW: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    if tl.load(num_sampled_ptr + b) == 0:
        return
    if tl.load(num_valid_ptr + b) > 0:
        return
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    if seq_len < 2:
        return
    row = req * token_ids_stride
    # script of the context: majority flag over the last WINDOW tokens (ties to Dravidian)
    w = tl.arange(0, WINDOW).to(tl.int64)
    pos = seq_len - WINDOW + w
    ids = tl.load(token_ids_ptr + row + pos, mask=pos >= 0, other=0).to(tl.int64)
    ids = tl.minimum(tl.maximum(ids, 0), NF - 1)
    f = tl.load(flags_ptr + ids, mask=pos >= 0, other=0)
    deva = tl.sum((f == 1).to(tl.int32), axis=0)
    drav = tl.sum((f == 2).to(tl.int32), axis=0)
    group = tl.where(deva + drav == 0, 0, tl.where(drav >= deva, 2, 1))
    if tl.load(gate_ptr + group) == 0.0:
        return
    scale = tl.load(scale_ptr + group)
    a = tl.load(token_ids_ptr + row + seq_len - 2).to(tl.int64)
    c = tl.load(token_ids_ptr + row + seq_len - 1).to(tl.int64)
    alive = True
    for j in tl.static_range(CHAIN):
        key = a * V + c
        lo = tl.zeros((), tl.int64)
        hi = tl.zeros((), tl.int64) + M
        for _ in tl.static_range(LOG2M):
            open_ = lo < hi
            mid = (lo + hi) // 2
            v = tl.load(k2_ptr + mid, mask=open_ & (mid < M), other=0)
            right = v < key
            lo = tl.where(open_ & right, mid + 1, lo)
            hi = tl.where(open_ & (~right), mid, hi)
        v = tl.load(k2_ptr + lo, mask=lo < M, other=-1)
        hit2 = (lo < M) & (v == key)
        t2 = tl.load(n2_ptr + lo, mask=hit2, other=0)
        q2 = tl.load(p2_ptr + lo, mask=hit2, other=0.0)
        in_v = (c >= 0) & (c < V)
        t1 = tl.load(n1_ptr + c, mask=in_v, other=0)
        q1 = tl.load(p1_ptr + c, mask=in_v, other=0.0)
        t = tl.where(hit2, t2, t1)
        q = tl.where(hit2, q2, q1)
        alive = alive & (q > 0.0)
        if alive:
            tl.store(drafts_ptr + b * K + j, t)
            tl.store(conf_ptr + b * K + j, tl.minimum(q * scale, 1.0))
            a = c
            c = t


class Bytecomp2SuffixSpeculator(BytecompSuffixSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states: RequestState):
        super().__init__(vllm_config, device, req_states)
        spec = vllm_config.speculative_config
        assert spec is not None
        if not self.enable_adaptive_verification:
            raise ValueError("bytecomp2_suffix needs enable_adaptive_verification")
        opts: dict[str, Any] = dict(spec.speculator_options or {})
        gate = set(opts.get("gate", ["devanagari", "dravidian"]))
        scale = {**{g: 1.0 for g in GROUPS}, **dict(opts.get("scale") or {})}
        self.gate_t = torch.tensor([float(g in gate) for g in GROUPS], device=device)
        self.scale_t = torch.tensor([float(scale[g]) for g in GROUPS], device=device)
        if not hasattr(self, "script_flags"):
            from indicspec.drafters.vllm_script_ngram import _tokenizer_json
            from indicspec.tokens.script import token_scripts

            flags = token_scripts(_tokenizer_json(vllm_config))
            self.script_flags = torch.tensor(flags, dtype=torch.int64, device=device)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if self.stats_path and not dummy_run and num_reqs > 0:
            self._observe(input_batch, num_sampled, num_rejected)
        drafts = SuffixSpeculator.propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile,
            num_speculative_tokens,
        )
        if dummy_run or num_reqs == 0 or self.m == 0 or self.chain == 0:
            return drafts
        token_ids = self.req_states.all_token_ids.gpu
        _bytecomp2_fill_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            self.req_states.total_len.gpu,
            num_sampled,
            self.num_valid,
            self.drafts,
            self.draft_token_confidence_probs,
            self.k2,
            self.n2,
            self.p2,
            self.n1,
            self.p1,
            self.script_flags,
            self.gate_t,
            self.scale_t,
            self.vocab,
            self.m,
            self.script_flags.numel(),
            K=self.num_speculative_steps,
            CHAIN=self.chain,
            LOG2M=self.log2m,
            WINDOW=8,
            num_warps=1,
        )
        if self.stats_path:
            self._record(input_batch)
        return self.drafts[:num_reqs]
