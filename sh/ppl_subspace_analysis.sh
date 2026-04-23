#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PY_BIN="${PYTHON:-python}"
"${PY_BIN}" "${ROOT_DIR}/scripts/ppl_subspace_analysis.py" "$@"
