"""vLLM 0.34 plug-in: byte-completion drafter on top of the built-in suffix drafter (D-034, arm A9).

vLLM's suffix drafter (with adaptive verification) runs unchanged. For each request for which it
finds no draft, a Triton kernel fills the draft slots with a successor chain from a static table
built from plain text and the target's tokenizer (``indicspec.drafters.bytecomp_table``): the most
frequent next token given the last two tokens (sorted-key binary search), backing off to the last
token, chained up to ``chain`` tokens. Each slot's confidence is the transition probability, so the
engine's adaptive verification forms the running product and verifies the chain only when it pays.
Slots after the chain keep confidence 0. The suffix drafter's own acceptance statistics are
untouched (requests with no suffix draft are excluded from them by vLLM).

Config::

    {"method": "bytecomp_suffix", "num_speculative_tokens": 24,
     "suffix_decoding_max_cached_requests": 0, "enable_adaptive_verification": true,
     "speculator_options": {"table": "/abs/path/bytecomp_qwen3-4b.npz", "chain": 8}}
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class BytecompSuffixConfig(SuffixSpeculatorConfig):
    speculator_class = "indicspec.drafters.vllm_bytecomp.BytecompSuffixSpeculator"
    supported_options = SuffixSpeculatorConfig.supported_options | frozenset({"speculator_options"})


@triton.jit
def _bytecomp_fill_kernel(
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
    V,
    M,
    K: tl.constexpr,
    CHAIN: tl.constexpr,
    LOG2M: tl.constexpr,
    ADAPTIVE: tl.constexpr,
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
            if ADAPTIVE:
                tl.store(conf_ptr + b * K + j, q)
            a = c
            c = t


class BytecompSuffixSpeculator(SuffixSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states: RequestState):
        super().__init__(vllm_config, device, req_states)
        spec = vllm_config.speculative_config
        assert spec is not None
        opts: dict[str, Any] = dict(spec.speculator_options or {})
        if not opts.get("table"):
            raise ValueError("bytecomp_suffix needs speculator_options.table (.npz)")
        data = np.load(Path(opts["table"]))
        self.vocab = int(data["vocab"])
        self.k2 = torch.from_numpy(data["k2"]).to(device)
        self.n2 = torch.from_numpy(data["n2"]).to(device)
        self.p2 = torch.from_numpy(data["p2"]).to(device)
        self.n1 = torch.from_numpy(data["n1"]).to(device)
        self.p1 = torch.from_numpy(data["p1"]).to(device)
        self.m = int(self.k2.numel())
        self.log2m = max(1, math.ceil(math.log2(self.m + 1)) + 1)
        self.chain = min(int(opts.get("chain", 8)), self.num_speculative_steps)
        logger.info(
            "bytecomp_suffix: %d order-2 contexts, vocab %d, chain %d, adaptive=%s",
            self.m,
            self.vocab,
            self.chain,
            self.enable_adaptive_verification,
        )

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
        drafts = super().propose(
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
        num_reqs = input_batch.num_reqs
        if dummy_run or num_reqs == 0 or self.m == 0:
            return drafts
        token_ids = self.req_states.all_token_ids.gpu
        _bytecomp_fill_kernel[(num_reqs,)](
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
            self.vocab,
            self.m,
            K=self.num_speculative_steps,
            CHAIN=self.chain,
            LOG2M=self.log2m,
            ADAPTIVE=self.enable_adaptive_verification,
            num_warps=1,
        )
        return self.drafts[:num_reqs]
