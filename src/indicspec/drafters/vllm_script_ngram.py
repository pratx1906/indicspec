"""vLLM 0.34 plug-in: script-aware copy drafter for adaptive verification (D-032, fix F1).

Drafting is vLLM's own GPU n-gram lookup (``NgramGPUSpeculator``: longest earlier suffix match of
``prompt_lookup_min``..``prompt_lookup_max`` tokens, rightmost; the next k tokens). This speculator
adds a per-slot confidence, which vLLM's adaptive verification uses to verify only the globally
best slots under its profiled cost curves:

    conf[slot j] = table[script of the last 8 tokens, match-length bucket, j]   for real draft slots
    conf[slot j] = 0                                                         for filler slots

The table comes from ``indicspec.drafters.calibrate`` (tuning-split logs only). With
``speculator_options: {pooled: true}`` the script-agnostic (pooled) table is used instead
(ablation).

Config (``--speculative-config``)::

    {"method": "script_ngram", "num_speculative_tokens": 24, "prompt_lookup_min": 2,
     "prompt_lookup_max": 16, "enable_adaptive_verification": true,
     "speculator_options": {"table": "/abs/path/script_ngram_conf_qwen3-4b.json"}}

Registered by the ``indicspec`` vLLM general plugin (``plugins/vllm``); needs the Triton attention
backend on sm_120 (``--attention-backend TRITON_ATTN``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramGPUSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

from indicspec.tokens.script import WINDOW, token_scripts

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)
METHOD = "script_ngram"


class ScriptNgramConfig(NgramGPUSpeculatorConfig):
    base_method = "ngram_gpu"
    speculator_class = "indicspec.drafters.vllm_script_ngram.ScriptNgramSpeculator"
    supported_options = frozenset({"speculator_options"})
    # Confidences come from a calibrated table, not from draft logits.
    adaptive_verification_uses_draft_logits = False


def _tokenizer_json(vllm_config: VllmConfig) -> Path:
    tok = vllm_config.model_config.tokenizer
    p = Path(tok) / "tokenizer.json"
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(tok, "tokenizer.json"))


class ScriptNgramSpeculator(NgramGPUSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states: RequestState):
        super().__init__(vllm_config, device, req_states)
        spec = vllm_config.speculative_config
        assert spec is not None
        opts: dict[str, Any] = dict(spec.speculator_options or {})
        path = opts.get("table") or os.environ.get("INDICSPEC_SCRIPT_TABLE")
        if not path:
            raise ValueError("script_ngram needs speculator_options.table (confidence table JSON)")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        k = self.num_speculative_steps
        if int(data["k"]) < k:
            raise ValueError(f"table k={data['k']} < num_speculative_tokens={k}")
        pooled = bool(opts.get("pooled", False))
        conf = torch.tensor(data["conf"], dtype=torch.float32)[:, :, :k]  # [G, B, k]
        if pooled:
            p = torch.tensor(data["pooled"], dtype=torch.float32)[:, :k]
            conf = p.unsqueeze(0).expand_as(conf).contiguous()
        self.conf_table = conf.to(device)
        self.boundaries = torch.tensor(data["boundaries"], dtype=torch.int64, device=device)
        flags = token_scripts(_tokenizer_json(vllm_config))
        vocab = vllm_config.model_config.get_vocab_size()
        flags = (flags + [0] * vocab)[: max(vocab, len(flags))]
        self.script_flags = torch.tensor(flags, dtype=torch.int64, device=device)
        self.enable_adaptive_verification = spec.enable_adaptive_verification
        self.draft_token_confidence_probs = torch.zeros(
            (self.max_num_reqs, k), dtype=torch.float32, device=device
        )
        self.k_iota = torch.arange(k, device=device)
        self.win_iota = torch.arange(WINDOW, device=device)
        logger.info(
            "script_ngram: table %s (pooled=%s), k=%d, window %d-%d, adaptive=%s",
            path,
            pooled,
            k,
            self.min_n,
            self.max_n,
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
        if dummy_run or not self.enable_adaptive_verification or num_reqs == 0:
            return drafts
        idx = input_batch.idx_mapping[:num_reqs].to(torch.int64)
        lp1 = self.max_model_len + 1
        score = self.scratch[:num_reqs].max(dim=1).values  # packed (n, pos) of the best match
        has = score > 0
        s1 = (score - 1).clamp(min=0)
        n = torch.where(has, s1 // lp1, torch.zeros_like(s1))
        pos = s1 - n * lp1
        start = pos + n
        seq_len = self.req_states.total_len.gpu[idx].to(torch.int64)
        avail = (seq_len - start).clamp(min=0)
        ok = has & (num_sampled[:num_reqs] > 0)
        valid = (self.k_iota[None, :] < avail[:, None]) & ok[:, None]
        # Script of the context: majority flag over the last WINDOW tokens.
        tok_pos = (seq_len[:, None] - WINDOW + self.win_iota[None, :]).clamp(min=0)
        ids = self.req_states.all_token_ids.gpu[idx[:, None], tok_pos].to(torch.int64)
        ids = ids.clamp(min=0, max=self.script_flags.numel() - 1)
        f = self.script_flags[ids]
        deva = (f == 1).sum(dim=1)
        drav = (f == 2).sum(dim=1)
        group = torch.where(
            (deva + drav) == 0,
            torch.zeros_like(deva),
            torch.where(drav >= deva, torch.full_like(deva, 2), torch.ones_like(deva)),
        )
        b = torch.bucketize(n, self.boundaries, right=False)
        conf = self.conf_table[group, b]  # [num_reqs, k]
        self.draft_token_confidence_probs[:num_reqs] = torch.where(
            valid, conf, torch.zeros_like(conf)
        )
        return drafts
