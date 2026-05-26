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
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-count", type=int, default=None)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "5", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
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
    log.info("Threshold: %s, samples: %d", args.threshold, n_samples)

    counts = {}
    for g in gcn0_list:
        counts[g] = int((feature_filtered[g] > 0).sum())

    log.info("%-8s %10s %s", "GCN0", "molecules", "status")
    log.info("-" * 35)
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
        log.info("%-8s %10d %s", g, c, status)

    log.info("Missing (%d): %s", len(missing), missing)
    log.info("Low frequency < %d (%d): %s", args.min_count, len(low_freq), low_freq)

    supplement_missing = missing
    supplement_low = [g for g in low_freq if g not in singletons]
    log.info("=== Supplement suggestions ===")
    log.info("Must supplement (missing): %s", supplement_missing)
    log.info("Should supplement (low freq, excluding singletons): %s", supplement_low)
    log.info("(Singletons: %s)", sorted(singletons))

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
    log.info("Saved to %s", output_path)


if __name__ == "__main__":
    main()
