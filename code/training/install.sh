#!/bin/bash
set -x
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
~/.local/bin/uv venv .venv --python /usr/bin/python3
~/.local/bin/uv pip install -p .venv/bin/python torch
~/.local/bin/uv pip install -p .venv/bin/python llamafactory huggingface_hub
.venv/bin/python -c "import torch; print(\"TORCH_OK\", torch.__version__, torch.cuda.is_available())"
.venv/bin/llamafactory-cli version
echo INSTALL_ALL_DONE
