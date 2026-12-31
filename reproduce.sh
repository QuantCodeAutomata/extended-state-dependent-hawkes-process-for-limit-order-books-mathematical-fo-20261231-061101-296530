#!/usr/bin/env bash
# Runs the tests and the four experiments.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
