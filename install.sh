#!/usr/bin/env bash
# Install FlashRT into the active conda environment (see docs/setup.md).
# Prerequisite:
#   conda create -n flashrt python=3.13 -y
#   conda activate flashrt
# Target GPU vendor: FLASHRT_TARGET=cuda (default) or rocm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TARGET="${FLASHRT_TARGET:-cuda}"
if [ "$TARGET" = rocm ]; then
    # torch 2.11.0 is built against ROCm 7.2; the GPU arch defaults to gfx950
    # (export PYTORCH_ROCM_ARCH for a different one).
    export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx950}"
    export GPU_ARCHS="${GPU_ARCHS:-${PYTORCH_ROCM_ARCH}}"
    TORCH_INDEX="https://download.pytorch.org/whl/rocm7.2"
elif [ "$TARGET" = cuda ]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu130"
else
    echo "FLASHRT_TARGET must be 'cuda' or 'rocm', got '$TARGET'" >&2
    exit 1
fi

# Build tooling for the --no-build-isolation builds below.
pip install pip==25.1 setuptools==78.1.1

pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url "$TORCH_INDEX"

if [ "$TARGET" = rocm ]; then
    # Fail here rather than deep inside a source build if the index served a
    # CPU or CUDA wheel.
    python - <<'PY'
import torch
assert torch.version.hip is not None, (
    "installed torch is not a ROCm/HIP build (torch.version.hip is None)")
print(f"[ok] torch {torch.__version__} (HIP {torch.version.hip})")
PY
fi

pip install -r "requirements/${TARGET}.txt"
pip install uv

# Cap build parallelism; some files need several GB of compiler memory
# each. Export MAX_JOBS to override.
export MAX_JOBS="${MAX_JOBS:-$(( $(nproc) < 32 ? $(nproc) : 32 ))}"

# FlashRT (editable, so repo-relative paths keep working) and its kernels.
pip install -e .
pip install -e ./flashrt_kernels

mkdir -p third_party

# Flash Attention (one clone; built per vendor below).
if [ ! -d third_party/flash-attention ]; then
    git clone https://github.com/Dao-AILab/flash-attention third_party/flash-attention
fi
if [ "$TARGET" = rocm ]; then
    # AITER (AMD's kernel library, which backs the attention path); kernels
    # compile on first use. --no-deps stops setuptools from resolving AITER's
    # unpinned torch against PyPI and clobbering the ROCm build.
    if [ ! -d third_party/aiter ]; then
        git clone --recursive https://github.com/ROCm/aiter.git third_party/aiter
    fi
    (cd third_party/aiter && python setup.py develop --no-deps)

    # Flash Attention on the ROCm Triton backend: provides the flash_attn
    # package the flash_attention_2 model loads need, and the flash_attn.ops
    # rotary kernels vLLM imports.
    (
        cd third_party/flash-attention
        FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
        FLASH_ATTENTION_SKIP_CK_BUILD=TRUE \
        BUILD_TARGET=rocm \
            uv pip install -v . --no-build-isolation
    )
else
    # FA2 (repo root) and FA4 (flash_attn/cute). FA2 is skipped if already installed.
    if ! pip show flash-attn >/dev/null 2>&1; then
        # MAX_JOBS=4 per upstream guidance; higher can run out of memory.
        (cd third_party/flash-attention && \
            MAX_JOBS=4 uv pip install . --no-build-isolation)
    fi
    # [cu13] is required for `import cutlass`; --prerelease=allow because
    # cute sometimes pins .dev cutlass-dsl versions.
    (cd third_party/flash-attention/flash_attn/cute && \
        uv pip install '.[cu13]' --no-build-isolation --prerelease=allow)
fi

# vLLM, built against the torch installed above.
if [ ! -d third_party/vllm ]; then
    git clone --branch v0.19.0 https://github.com/vllm-project/vllm.git third_party/vllm
fi
(
    cd third_party/vllm
    python use_existing_torch.py
    if [ "$TARGET" = rocm ]; then
        # rocm.txt rather than rocm-build.txt: the latter pins the upstream
        # `triton` wheel, which would displace the ROCm Triton from the torch
        # wheel. It lacks cmake, so install that here for --no-build-isolation.
        uv pip install 'cmake>=3.26.1,<4' -r requirements/rocm.txt
        VLLM_TARGET_DEVICE=rocm uv pip install --no-build-isolation -e .
    else
        uv pip install -r requirements/build.txt
        uv pip install --no-build-isolation -e .
    fi
)

# vLLM-Omni, pinned to a known-good commit.
if [ ! -d third_party/vllm-omni ]; then
    git clone https://github.com/vllm-project/vllm-omni.git third_party/vllm-omni
fi
git -C third_party/vllm-omni checkout --quiet fcda835f4d32737e9f1212fc95c804e37ea0ef7c
if [ "$TARGET" = rocm ]; then
    # --no-build-isolation so the build sees the environment's packaging /
    # setuptools_scm; uv's isolated build env ships a `packaging` too old.
    (cd third_party/vllm-omni && \
        VLLM_OMNI_TARGET_DEVICE=rocm uv pip install --no-build-isolation -e .)
else
    (cd third_party/vllm-omni && VLLM_OMNI_TARGET_DEVICE=cuda uv pip install -e .)
fi

# SAM3
if [ ! -d third_party/sam3-realtime ]; then
    git clone https://github.com/matteo-tafuro/sam3-realtime.git third_party/sam3-realtime
fi
(cd third_party/sam3-realtime && uv pip install -e .)
