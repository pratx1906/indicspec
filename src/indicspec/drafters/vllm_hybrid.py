"""vLLM 0.34 plug-in: EAGLE-3 head + suffix drafter, chosen per request and step (D-035, arm A12).

Every step both drafters propose: the EAGLE-3 head (a trained draft head reading the target's hidden
states) for ``eagle_steps`` tokens, and vLLM's GPU suffix drafter (copying from the request's own
prompt and output) for up to ``num_speculative_tokens``. For each request the draft with the larger
expected number of accepted tokens wins, where the expectation is the sum of the running products of
the per-slot confidences that adaptive verification already uses (the head's from vLLM's online
acceptance estimator over its logits, the suffix drafter's from its online match statistics). The
winning draft and its confidences go to adaptive verification, which then sizes verification to the
load, so drafting shrinks when many users share the GPU.

Each drafter's online statistics only see the outcomes of its own drafts: the head's estimator
is given zero counts for requests that used the suffix draft, and the suffix drafter's bucket is
cleared for requests that used the head's draft.

Lossless under greedy and sampled decoding as long as drafts are proposed greedily (the default
``draft_sample_method``); probabilistic draft sampling is refused because the suffix drafter has no
draft distribution.

Config::

    {"method": "hybrid_eagle3_suffix", "model": "/abs/path/head", "num_speculative_tokens": 16,
     "suffix_decoding_max_cached_requests": 0, "enable_adaptive_verification": true,
     "speculator_options": {"eagle_steps": 5, "margin": 0.0}}
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

from indicspec.drafters.governor import DrafterBandit

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class HybridEagleSuffixConfig(Eagle3SpeculatorConfig):
    speculator_class = "indicspec.drafters.vllm_hybrid.HybridEagleSuffixSpeculator"
    supported_options = Eagle3SpeculatorConfig.supported_options | frozenset({"speculator_options"})
    prefer_dense_token_history = True  # the suffix drafter scans all_token_ids on the GPU

    @classmethod
    def matches(cls, spec: Any) -> bool:
        return False


def expected_accepted(conf: torch.Tensor) -> torch.Tensor:
    """Expected number of accepted draft tokens: sum over slots of the running product."""
    return torch.cumprod(conf, dim=1).sum(dim=1)


def choose(
    suffix_conf: torch.Tensor, suffix_valid: torch.Tensor, head_conf: torch.Tensor, margin: float
) -> torch.Tensor:
    """True where the suffix draft is used (it has a draft and wins by at least ``margin``)."""
    return (suffix_valid > 0) & (
        expected_accepted(suffix_conf) >= expected_accepted(head_conf) + margin
    )


class HybridEagleSuffixSpeculator(EagleSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states: RequestState):
        super().__init__(vllm_config, device)
        spec = vllm_config.speculative_config
        assert spec is not None
        if not self.enable_adaptive_verification:
            raise ValueError("hybrid_eagle3_suffix needs enable_adaptive_verification")
        if spec.draft_sample_method == "probabilistic":
            raise ValueError("hybrid_eagle3_suffix needs greedy draft proposals")
        opts: dict[str, Any] = dict(spec.speculator_options or {})
        self.eagle_steps = max(1, min(int(opts.get("eagle_steps", 5)), self.num_speculative_steps))
        self.margin = float(opts.get("margin", 0.0))
        # mode "gate" (v2): decide from the suffix draft first; when every request in the batch
        # takes the suffix draft, the head only runs its first step (keeps its KV cache current)
        # and skips its multi-step decode. Above ``heavy_reqs`` requests the head is always used.
        self.mode = str(opts.get("mode", "both"))
        self.suffix_min = float(opts.get("suffix_min", 2.0))
        self.heavy_reqs = int(opts.get("heavy_reqs", 4))
        self.suffix_len = int(opts.get("suffix_len", 0))
        # mode "govern" (D-039): like "skip", but on steps where some requests need the head, a
        # bandit picks head "on"/"off" per batch-size bucket from measured tokens per ms
        # (indicspec.drafters.governor); no cost model to calibrate.
        self.bandit = DrafterBandit(
            min_samples=int(opts.get("gov_min_samples", 20)),
            explore=float(opts.get("gov_explore", 0.05)),
            ema=float(opts.get("gov_ema", 0.1)),
        )
        self._gov_pending: tuple[int, str, float] | None = None
        self._last_tokens: int | None = None
        self._gov_steps = 0
        self.gov_force = opts.get("gov_force")  # "on"/"off": fixed mode (diagnostics)
        self.suffix = SuffixSpeculator(vllm_config, device, req_states)
        self.used_suffix = torch.zeros(self.max_num_reqs, dtype=torch.bool, device=device)
        self.minus_one = torch.tensor(-1, dtype=torch.int32, device=device)
        logger.info(
            "hybrid_eagle3_suffix: K=%d, eagle_steps=%d, margin=%.2f",
            self.num_speculative_steps,
            self.eagle_steps,
            self.margin,
        )

    # --- the head drafts only ``eagle_steps`` tokens, also inside captured CUDA graphs ---
    # vLLM captures the head's multi-step decode graph with the configured K (here the suffix
    # drafter's 24) and replays all K steps whatever ``num_speculative_tokens`` propose() is given,
    # which made the hybrid run 24 head steps per iteration (D-035 first check: 27.7 ms per step
    # against 16.6 ms for the head alone). Clamping the step count at both decode entry points
    # makes the captured graphs, and eager runs, stop after ``eagle_steps``.
    def _clamp_steps(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if "num_speculative_steps" in kwargs:
            kwargs["num_speculative_steps"] = min(kwargs["num_speculative_steps"], self.eagle_steps)
            return args
        if len(args) >= 7:
            a = list(args)
            a[6] = min(int(a[6]), self.eagle_steps)
            return tuple(a)
        return args

    def _fused_multi_step_decode(self, *args: Any, **kwargs: Any) -> None:
        args = self._clamp_steps(args, kwargs)
        super()._fused_multi_step_decode(*args, **kwargs)

    def _decode(self, *args: Any, **kwargs: Any) -> None:
        args = self._clamp_steps(args, kwargs)
        super()._decode(*args, **kwargs)

    def _run_multi_step_decode(self, *args: Any, **kwargs: Any) -> None:
        # gate mode: a one-token head draft needs no multi-step decode (and no graph replay)
        steps = kwargs.get("num_speculative_steps", args[-1] if args else None)
        if steps is not None and int(steps) <= 1:
            return
        super()._run_multi_step_decode(*args, **kwargs)

    # --- request lifecycle: forward to both drafters ---
    def add_request(self, req_index: int) -> None:
        super().add_request(req_index)
        self.suffix.add_request(req_index)

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        super().on_requests_finished(set(finished_req_ids))
        self.suffix.on_requests_finished(finished_req_ids)

    def reset_state(self) -> None:
        super().reset_state()
        self.suffix.reset_state()

    def observe_verification(
        self, idx_mapping: torch.Tensor, num_sampled: torch.Tensor, num_rejected: torch.Tensor
    ) -> None:
        # The head's estimator learns only from steps that verified the head's draft.
        n = idx_mapping.shape[0]
        used = self.used_suffix[idx_mapping[:n].to(torch.int64)]
        if self.mode == "govern" and n > 0:
            self._last_tokens = int(num_sampled[:n].sum().item())
        zero = torch.zeros_like(num_sampled[:n])
        super().observe_verification(
            idx_mapping,
            torch.where(used, zero, num_sampled[:n]),
            torch.where(used, torch.zeros_like(num_rejected[:n]), num_rejected[:n]),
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
        k = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        ke = max(1, min(self.eagle_steps, k))
        n = input_batch.num_reqs
        if self.mode in ("gate", "skip", "govern") and not dummy_run and n > 0 and k > 0:
            return self._propose_gated(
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
                mm_inputs,
                is_profile,
                num_speculative_tokens,
                k,
                ke,
                n,
            )
        head = super().propose(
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
            ke,
        )
        if dummy_run or n == 0 or k == 0:
            return head
        # Slots past the head's chain: repeat its last token with confidence 0 (never verified).
        conf = self.draft_token_confidence_probs
        if ke < self.num_speculative_steps:
            self.draft_tokens[:n, ke:] = self.draft_tokens[:n, ke - 1 : ke]
            conf[:n, ke:] = 0.0
        self.suffix.propose(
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
        s_conf = self.suffix.draft_token_confidence_probs[:n]
        use = choose(s_conf, self.suffix.num_valid[:n], conf[:n], self.margin)
        self.draft_tokens[:n] = torch.where(
            use[:, None], self.suffix.drafts[:n], self.draft_tokens[:n]
        )
        conf[:n] = torch.where(use[:, None], s_conf, conf[:n])
        req = input_batch.idx_mapping[:n].to(torch.int64)
        self.used_suffix[req] = use
        # The suffix drafter's statistics learn only from steps that verified its draft.
        lb = self.suffix.last_bucket
        lb[req] = torch.where(use, lb[req], self.minus_one)
        return self.draft_tokens[:n]

    def _propose_gated(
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
        dp_sync_state: Any,
        mm_inputs: Any,
        is_profile: bool,
        num_speculative_tokens: int | None,
        k: int,
        ke: int,
        n: int,
    ) -> torch.Tensor:
        """Suffix first; the head drafts its full chain only if a request in the batch needs it."""
        self.suffix.propose(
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
            False,
            False,
            mm_inputs,
            is_profile,
            num_speculative_tokens,
        )
        s_conf = self.suffix.draft_token_confidence_probs[:n]
        if n > self.heavy_reqs:
            use = torch.zeros(n, dtype=torch.bool, device=s_conf.device)
            ke_run = ke
        else:
            if self.suffix_len > 0:
                # match-length rule: the suffix draft is used when the copier found a match of at
                # least ``suffix_len`` tokens (copying text); unlike its online confidences this
                # signal does not depend on the suffix draft having been chosen before
                use = self.suffix.num_valid[:n] >= self.suffix_len
            else:
                use = (self.suffix.num_valid[:n] > 0) & (
                    expected_accepted(s_conf) >= self.suffix_min
                )
            ke_run = 1 if bool(use.all()) else ke
        if self.mode == "govern":
            now = time.perf_counter()
            if self._gov_pending is not None and self._last_tokens is not None:
                pn, pmode, pt = self._gov_pending
                self.bandit.update(pn, pmode, self._last_tokens, (now - pt) * 1000.0)
            self._gov_pending = None
            if ke_run != 1:  # some request needs the head: let the bandit decide
                mode = self.gov_force or self.bandit.choose(n)
                self._gov_pending = (n, mode, now)
                if mode == "off":
                    ke_run = 1  # skip the head; those requests get the copier's draft
            self._gov_steps += 1
            if self._gov_steps % 5000 == 0:
                logger.info("govern: %s", self.bandit.summary())
        if self.mode in ("skip", "govern") and ke_run == 1:
            # skip mode: the head does not run at all on steps where every request uses the
            # suffix draft (its draft KV for those positions is left unwritten; drafts stay
            # lossless, the head may accept less right after a switch back to it)
            req = input_batch.idx_mapping[:n].to(torch.int64)
            self.draft_tokens[:n] = self.suffix.drafts[:n]
            self.draft_token_confidence_probs[:n] = s_conf
            self.used_suffix[req] = True
            return self.draft_tokens[:n]
        super().propose(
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
            False,
            False,
            mm_inputs,
            is_profile,
            ke_run,
        )
        conf = self.draft_token_confidence_probs
        if ke_run < self.num_speculative_steps:
            self.draft_tokens[:n, ke_run:] = self.draft_tokens[:n, ke_run - 1 : ke_run]
            conf[:n, ke_run:] = 0.0
        self.draft_tokens[:n] = torch.where(
            use[:, None], self.suffix.drafts[:n], self.draft_tokens[:n]
        )
        conf[:n] = torch.where(use[:, None], s_conf, conf[:n])
        req = input_batch.idx_mapping[:n].to(torch.int64)
        self.used_suffix[req] = use
        lb = self.suffix.last_bucket
        lb[req] = torch.where(use, lb[req], self.minus_one)
        return self.draft_tokens[:n]
