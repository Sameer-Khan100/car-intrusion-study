#!/usr/bin/env bash
# Rebuild everything: data, windows, all folds, tables and figures.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src

python -m car_intrusion download
python -m car_intrusion prepare
python -m car_intrusion run
python -m car_intrusion report
python -m car_intrusion followup
