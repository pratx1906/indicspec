"""Entry point for vLLM's ``vllm.general_plugins`` group: puts the repo's ``src`` on sys.path in every
vLLM process and registers IndicSpec's speculative methods (D-032). Install into the vLLM venv with
``uv pip install --python <venv>/bin/python --no-deps --no-build-isolation -e plugins/vllm``.
"""

import os
import sys
from pathlib import Path

SRC = os.environ.get("INDICSPEC_SRC") or str(Path(__file__).resolve().parents[2] / "src")


def register() -> None:
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from indicspec.drafters.vllm_plugin import register as _register

    _register()
