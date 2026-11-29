#!/usr/bin/env bash
# D-035: separate venv for vLLM Speculators (drafter training); keeps venv-vllm untouched.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
V=~/.cache/indicspec/venv-train
[ -d "$V" ] || uv venv -p 3.12 "$V"
uv pip install -p "$V/bin/python" speculators
"$V/bin/python" -c "import torch, speculators; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'arch', torch.cuda.get_arch_list()); print('speculators', speculators.__version__)"
"$V/bin/speculators" --help | head -30
