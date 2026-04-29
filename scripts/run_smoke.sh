#!/bin/bash
# Smoke test script: runs full pipeline for both ML and DL configs.
# Usage: bash scripts/run_smoke.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo "=== Step 1: Generating sample data ==="
python scripts/make_sample_data.py

echo ""
echo "=== Step 2: Running ML (RandomForest) pipeline ==="
python -m src.main --config configs/ml_random_forest.yaml

echo ""
echo "=== Step 3: Running DL (TabularMLP) pipeline ==="
python -m src.main --config configs/dl_mlp.yaml

echo ""
echo "=== Smoke test completed successfully! ==="
