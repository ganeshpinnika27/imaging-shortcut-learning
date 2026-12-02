#!/usr/bin/env bash
# Run both imaging experiments end to end.
#
#   ./run_all.sh --test    synthetic smoke test with planted shortcuts, ~2 min
#   ./run_all.sh           the real datasets
#
# Expects the `imaging` conda environment and scripts/00_download.sh to have
# been run first.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ENV_PREFIX="${CONDA_PREFIX_OVERRIDE:-$(conda info --base 2>/dev/null)/envs/imaging}"
if [[ -d "$ENV_PREFIX" ]]; then
    export PATH="$ENV_PREFIX/bin:$PATH"
elif ! command -v python >/dev/null; then
    echo "cannot find the imaging environment; run: mamba env create -f environment.yml" >&2
    exit 1
fi

if [[ "${1:-}" == "--test" ]]; then
    CONFIG=tests/test_config.yaml
    echo "=== building synthetic data with planted shortcuts"
    python tests/make_synthetic.py --outdir tests/data

    echo "=== experiment 1: slide leakage (synthetic)"
    python src/train_pcam.py --config "$CONFIG"

    echo "=== experiment 2: background shortcut (synthetic)"
    python src/train_plant.py --config "$CONFIG"

    echo "=== checking the planted shortcuts were detected"
    python tests/check_test_run.py --results results_test
    echo "test passed"
    exit 0
fi

echo "=== experiment 1: cancer histopathology, random versus slide-held-out split"
python src/train_pcam.py

echo "=== experiment 2: plant disease, whole image versus background only"
python src/train_plant.py

echo "=== Grad-CAM attention measurement"
python src/explain.py

echo "=== near-duplicate leakage across Hamming thresholds"
python src/duplicate_report.py

echo "=== figures"
python src/figures.py

echo
echo "=== done"
echo "results: results/pcam, results/plant, results/figures"
