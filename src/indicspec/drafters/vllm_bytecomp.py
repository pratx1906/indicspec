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
        # Diagnostic counters (D-034 diagnosis): per (draft source, context script), the steps, the
        # draft tokens the engine actually verified (accepted + rejected) and those it accepted.
        # Sources: 0 none, 1 suffix draft, 2 byte-completion fallback. Written to opts["stats"].
        self.stats_path = opts.get("stats")
        if self.stats_path:
            from indicspec.drafters.vllm_script_ngram import _tokenizer_json
            from indicspec.tokens.script import token_scripts

            flags = token_scripts(_tokenizer_json(vllm_config))
            self.script_flags = torch.tensor(flags, dtype=torch.int64, device=device)
            self.last_src = torch.full((self.max_num_reqs,), -1, dtype=torch.int64, device=device)
            self.last_grp = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
            self.counts = torch.zeros(3, 3, 3, dtype=torch.float64, device=device)
            self.calls = 0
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
        if self.stats_path and not dummy_run and input_batch.num_reqs > 0:
            self._observe(input_batch, num_sampled, num_rejected)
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
        if self.stats_path:
            self._record(input_batch)
        return self.drafts[:num_reqs]

    def _observe(
        self, input_batch: InputBatch, num_sampled: torch.Tensor, num_rejected: torch.Tensor
    ) -> None:
        """Fold the engine's verdict on each request's previous draft into the counters."""
        n = input_batch.num_reqs
        req = input_batch.idx_mapping[:n].to(torch.int64)
        src, grp = self.last_src[req], self.last_grp[req]
        ns = num_sampled[:n].to(torch.int64)
        ok = (src >= 0) & (ns > 0)
        acc = (ns - 1).clamp(min=0).to(torch.float64)
        ver = acc + num_rejected[:n].to(torch.float64)
        idx = (src.clamp(min=0) * 3 + grp).masked_select(ok)
        flat = self.counts.view(9, 3)
        flat[:, 0].index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
        flat[:, 1].index_add_(0, idx, ver.masked_select(ok))
        flat[:, 2].index_add_(0, idx, acc.masked_select(ok))
        self.calls += 1
        if self.calls % 500 == 0:
            self._dump()

    def _record(self, input_batch: InputBatch) -> None:
        """Remember, per request, where this step's draft came from and the context script."""
        n = input_batch.num_reqs
        req = input_batch.idx_mapping[:n].to(torch.int64)
        has_suffix = self.num_valid[:n] > 0
        has_fb = (~has_suffix) & (self.draft_token_confidence_probs[:n, 0] > 0)
        one, two, zero = (torch.full_like(req, v) for v in (1, 2, 0))
        self.last_src[req] = torch.where(has_suffix, one, torch.where(has_fb, two, zero))
        seq = self.req_states.total_len.gpu[req].to(torch.int64)
        pos = (seq[:, None] - 8 + torch.arange(8, device=seq.device)[None, :]).clamp(min=0)
        ids = self.req_states.all_token_ids.gpu[req[:, None], pos].to(torch.int64)
        f = self.script_flags[ids.clamp(min=0, max=self.script_flags.numel() - 1)]
        deva, drav = (f == 1).sum(1), (f == 2).sum(1)
        g = torch.where(drav >= deva, torch.full_like(deva, 2), torch.ones_like(deva))
        self.last_grp[req] = torch.where((deva + drav) == 0, torch.zeros_like(deva), g)

    def _dump(self) -> None:
        import json

        c = self.counts.cpu().tolist()
        names, groups = ("none", "suffix", "fallback"), ("other", "devanagari", "dravidian")
        out = {
            f"{names[s]}/{groups[g]}": dict(
                zip(("steps", "verified", "accepted"), c[s][g], strict=True)
            )
            for s in range(3)
            for g in range(3)
        }
        Path(str(self.stats_path)).write_text(json.dumps(out, indent=1), encoding="utf-8")
