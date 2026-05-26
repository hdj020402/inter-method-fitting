"""
Analyze GCN0 feature coverage under a given RMSD threshold.
Reports: missing features, low-frequency features, and per-feature molecule counts.
Outputs coverage.json to supplement/ for downstream scripts.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/analyze_coverage.py --config ../../configs/<pair>.yaml [--threshold 0.01]
"""

import argparse
import json
import os
import pandas as pd
from config_loader import load_config, load_gcn0_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-count", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    feat = load_gcn0_features()
    gcn0_list = feat["gcn0"]
    singletons = set(feat["singletons"])
    if args.threshold is None:
        args.threshold = cfg["supplement"]["threshold"]
    if args.min_count is None:
        args.min_count = cfg["supplement"]["min_count"]

    feature = pd.read_parquet("feature.parquet")
    target = pd.read_parquet("target.parquet")

    mask = target["rmsd"] < args.threshold
    feature_filtered = feature.loc[mask]
    n_samples = int(mask.sum())
    print(f"Threshold: {args.threshold}, samples: {n_samples}")
    print()

    counts = {}
    for g in gcn0_list:
        counts[g] = int((feature_filtered[g] > 0).sum())

    print(f"{'GCN0':<8} {'molecules':>10} {'status'}")
    print("-" * 35)
    missing = []
    low_freq = []
    for g in gcn0_list:
        c = counts[g]
        if c == 0:
            status = "MISSING"
            missing.append(g)
        elif c < args.min_count:
            status = "LOW"
            low_freq.append(g)
        else:
            status = ""
        print(f"{g:<8} {c:>10} {status}")

    print()
    print(f"Missing ({len(missing)}): {missing}")
    print(f"Low frequency < {args.min_count} ({len(low_freq)}): {low_freq}")

    supplement_missing = missing
    supplement_low = [g for g in low_freq if g not in singletons]
    print()
    print("=== Supplement suggestions ===")
    print(f"Must supplement (missing): {supplement_missing}")
    print(f"Should supplement (low freq, excluding singletons): {supplement_low}")
    print(f"(Singletons: {sorted(singletons)})")

    os.makedirs("supplement", exist_ok=True)
    output = {
        "threshold": args.threshold,
        "min_count": args.min_count,
        "n_samples": n_samples,
        "counts": counts,
        "missing": missing,
        "low_freq": low_freq,
        "supplement_missing": supplement_missing,
        "supplement_low": supplement_low,
    }
    output_path = os.path.join("supplement", "coverage.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
