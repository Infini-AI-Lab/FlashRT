#!/usr/bin/env bash
# WorldPlay web frontend (WebRTC). Start a backend first (any script in this
# directory) and wait for the "WorldPlay backend READY" log line, then run
# this and open http://localhost:8080 in a browser.
#
# FLASHRT_HOST / FLASHRT_PORT override the bind address. (HOST/PORT are not
# used because conda activation sets HOST to a compiler triplet, which
# aiohttp would try to resolve as a hostname.)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python -m flashrt.apps.worldplay.frontend.server \
    --host "${FLASHRT_HOST:-0.0.0.0}" \
    --port "${FLASHRT_PORT:-8080}" \
    "$@"
