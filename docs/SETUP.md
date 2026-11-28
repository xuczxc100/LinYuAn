# Setup and optional neural backend

The Core reference implementation and delayed-association generator use the Python standard library. The trainable GRU baseline is an optional PyTorch backend.

## CPU-only development

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python 'numpy>=2.0,<3'
uv pip install --python .venv/bin/python 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The `ml` optional dependency group records compatible dependency versions, while the explicit index above selects the CPU wheel.

## CUDA / older GPUs

The project pins PyTorch 2.14.1 intentionally, rather than following the newest major automatically. PyTorch's 2.15 release uses CUDA 13.2 by default and CUDA 13.4 alongside it; PyTorch's packaging notice says CUDA 12.6 wheels stop at 2.14 because CUDA 13.x binaries drop Maxwell/Pascal/Volta. NVIDIA lists the GTX 1070 Ti at compute capability 6.1. Thus the 2.14.1 CUDA 12.6 wheel is the compatibility candidate for the proposed GPU, not a verified deployment result. The development host has no NVIDIA GPU, so only the CPU wheel is tested so far.

References:

- PyTorch 2.14.1 wheel variants: https://pytorch.org/get-started/previous-versions/
- PyTorch 2.15 release and CUDA wheel versions: https://pytorch.org/blog/pytorch-2-15-release-blog/
- CUDA 12.6 wheel support notice for Pascal: https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432
- NVIDIA compute capability table (GTX 1070 Ti = 6.1): https://developer.nvidia.com/cuda/gpus/legacy

For a target NVIDIA system, install a PyTorch build matching that host's driver/toolkit and verify `torch.cuda.is_available()` before running training. Do not blindly install the CPU wheel on the GPU host.

```bash
uv pip install --python .venv/bin/python 'numpy>=2.0,<3'
uv pip install --python .venv/bin/python 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")'
```

If CUDA is unavailable, use CPU mode; there is no silent claim that a GPU accelerated the run. Experiment seeds control the generated episode ranges and PyTorch initialization, but the current implementation does not enable deterministic CUDA algorithms and does not promise bit-for-bit reproducibility across GPU hardware, drivers, or PyTorch builds. The recorded pilot is CPU-only.
