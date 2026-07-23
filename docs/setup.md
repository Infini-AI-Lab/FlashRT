# Installation and setup

## Requirements

- Linux with NVIDIA or AMD GPUs. The optimized backends were developed on
  NVIDIA B200 and AMD MI355X GPUs. More GPUs enable the larger deployment
  variants.
- CUDA 12.9 or newer for NVIDIA, or ROCm 7.2 for AMD.

## Install

```bash
git clone <this-repo>
cd FlashRT

conda create -n flashrt python=3.13 -y
conda activate flashrt

bash install.sh   # CUDA, the default
# for ROCm:  FLASHRT_TARGET=rocm bash install.sh
```

`install.sh` installs the Python dependencies, `flashrt` and its kernels,
and the third-party engines under `third_party/`. It targets CUDA by
default. Set `FLASHRT_TARGET=rocm` for the ROCm build. The first run takes a
while, mostly in the engine builds. Re-running is safe.

The script builds flash-attn from source only when it is not already
installed, so you can optionally install a prebuilt wheel first to skip
that build. For the default stack (Python 3.13, cu130, torch 2.11):

```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130
pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu130torch2.11-cp313-cp313-linux_x86_64.whl
```

Community-built wheels for other combinations are at
[mjun0812/flash-attention-prebuild-wheels](https://github.com/mjun0812/flash-attention-prebuild-wheels).

## Model weights

Download the checkpoints for the applications you want to run (repeat
per application, or use `--all`):

```bash
python -m flashrt.weights <app>             # one or more application names
python -m flashrt.weights --all --dry-run   # preview what would be downloaded
```

Everything is downloaded to `checkpoints/` at the repo root, which the
application configs reference by relative path; components shared
between applications download once and are reused. All sources are
official HuggingFace repos; where an official release ships a
training-state pickle, the downloader converts it to safetensors once
(this transiently needs free space on the order of the pickle's size).
Models that load by HuggingFace repo id go to your HF cache on first
launch and need no download step.

If the repo lives on a small partition, put `checkpoints/` on larger
storage and symlink it before downloading
(`ln -s /big/disk/flashrt-checkpoints checkpoints`); the downloader and
the applications follow the link.

## Verifying the install

```bash
python -c "import flashrt; print(flashrt.__version__)"
python -m flashrt.apps.<app>.backend.launch --list   # any application name
```

Both should succeed from any working directory once the conda env is
active.
