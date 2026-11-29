"""vLLM general-plugin hook: registers the project's custom speculative methods (D-032).

Kept free of torch/vLLM-worker imports so it is cheap in every vLLM process; the speculator class is
resolved lazily by its qualified name.
"""

from __future__ import annotations


def register() -> None:
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    name, qualname = "script_ngram", "indicspec.drafters.vllm_script_ngram.ScriptNgramConfig"
    try:
        register_speculative_method(name, qualname)
    except ValueError as exc:  # same registration repeated in this process
        if "already registered" not in str(exc):
            raise
