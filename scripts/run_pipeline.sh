#!/bin/bash
# Pipeline commands for inter-method fitting.
# Each section is self-contained — copy lines into your terminal as needed.
# Set CONFIG and DIR before running, or override via environment.
#
# Usage:
#   CONFIG="../../configs/<pair>.yaml" DIR="fitting/<pair>" bash scripts/run_pipeline.sh

set -euo pipefail

: "${CONFIG:?must be set to config path, e.g. ../../configs/m062x_cc-pvdz_vs_b3lyp_6-31g_d.yaml}"
: "${DIR:?must be set to fitting directory, e.g. fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d}"

echo "=== Step 1: Compute RMSD ==="
(cd "$DIR" && python ../../scripts/calc_rmsd.py --config "$CONFIG")

echo "=== Step 2: Build features ==="
(cd "$DIR" && python ../../scripts/build_features.py --config "$CONFIG")

echo "=== Step 3: Initial fitting (both directions) ==="
(cd "$DIR" && python ../../scripts/run_mlr.py --config "$CONFIG" --direction both)

echo "=== Step 4: Summary ==="
(cd "$DIR" && python ../../scripts/summary.py --config "$CONFIG")

echo "=== Step 5: Coverage analysis ==="
(cd "$DIR" && python ../../scripts/analyze_coverage.py --config "$CONFIG")

echo "=== Step 6: Find supplement candidates ==="
(cd "$DIR" && python ../../scripts/find_candidates.py --config "$CONFIG")

echo "=== Step 7: EXTERNAL — Submit Gaussian jobs ==="
echo "  .gjf files are in $DIR/supplement/inputs/"
echo "  Place .log files alongside the .gjf files."
echo "  Then continue with Step 8."

echo "=== Step 8: Filter optimized structures ==="
(cd "$DIR" && python ../../scripts/filter_optimized.py --config "$CONFIG")

echo "=== Step 9: Merge supplement data ==="
(cd "$DIR" && python ../../scripts/merge_supplement.py --config "$CONFIG")

echo "=== Step 9b: Coverage of merged data ==="
(cd "$DIR" && python ../../scripts/analyze_coverage.py --config "$CONFIG" \
    --feature feature_merged.parquet --target target_merged.parquet --prefix merged_)

echo "=== Step 10: Re-fit with supplement ==="
(cd "$DIR" && python ../../scripts/run_mlr.py --config "$CONFIG" --direction both \
    --feature feature_merged.parquet --target target_merged.parquet)

echo "=== Step 11: Final summary ==="
(cd "$DIR" && python ../../scripts/summary.py --config "$CONFIG")

echo "=== Done ==="
