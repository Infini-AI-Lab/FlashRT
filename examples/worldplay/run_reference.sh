#!/usr/bin/env bash
# WorldPlay: sequential reference backend (1 GPU, CUDA device 0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python -m flashrt.apps.worldplay.backend.launch --variant reference "$@"
