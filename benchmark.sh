#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export AIBENCH_ROOT="$ROOT"
exec "${PYTHON:-python3}" -m aibench.cli "$@"
