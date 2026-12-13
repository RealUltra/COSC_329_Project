#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export N_TRIALS="${N_TRIALS:-1}"
export RESULTS_DIR="results_demo"
.venv/bin/python -m src.run
