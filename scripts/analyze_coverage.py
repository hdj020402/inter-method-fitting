"""
Analyze GCN0 feature coverage under a given RMSD threshold.
Reports: missing features, low-frequency features, and per-feature molecule counts.
Outputs coverage.json to supplement/ for downstream scripts.

Usage:
    cd fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_2df_p/
    python ../../scripts/analyze_coverage.py --threshold 0.01
"""

import argparse
import json
import os
import pandas as pd

SINGLETON_GCN0 = {"C02", "C04", "F01", "N01", "N03", "O02"}

GCN0_LIST = [
    "C40", "C30", "C31", "C20", "C21", "C22", "C10", "C11", "C12", "C13",
    "C02", "C04", "N40", "N30", "N31", "N20", "N21", "N22", "N10", "N11",
    "N12", "N13", "N01", "N03", "O20", "O10", "O11", "O02", "F10", "F01",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--min-count", type=int, default=5,
                        help="Minimum molecule count to be considered sufficient")
    args = parser.parse_args()

    feature = pd.read_parquet("feature.parquet")
    target = pd.read_parquet("target.parquet")

    mask = target["rmsd"] < args.threshold
    feature_filtered = feature.loc[mask]
    n_samples = int(mask.sum())
    print(f"Threshold: {args.threshold}, samples: {n_samples}")
    print()

    # Count molecules that contain each GCN0 (value > 0)
    counts = {}
    for g in GCN0_LIST:
        counts[g] = int((feature_filtered[g] > 0).sum())

    # Display all
    print(f"{'GCN0':<8} {'molecules':>10} {'status'}")
    print("-" * 35)
    missing = []
    low_freq = []
    for g in GCN0_LIST:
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

    # Singletons: molecules whose specific GCN0 has only one possible structure
    # If missing, still must supplement (1 sample). But don't ask to increase count.
    supplement_missing = missing
    supplement_low = [g for g in low_freq if g not in SINGLETON_GCN0]
    print()
    print("=== Supplement suggestions ===")
    print(f"Must supplement (missing): {supplement_missing}")
    print(f"Should supplement (low freq, excluding singletons): {supplement_low}")
    print(f"(Singletons: {sorted(SINGLETON_GCN0)})")

    # Save structured output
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
