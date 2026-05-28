"""
Analyze GCN0 feature coverage across all RMSD thresholds.

Outputs go to supplement/coverage/<tag>/ where <tag> is derived from the
feature filename: feature.parquet → "init", feature_merged.parquet → "merged".
The active threshold's result is also written to supplement/coverage.json.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/analyze_coverage.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
import os
import pandas as pd
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


def analyze_one(feature, target, gcn0_list, singletons, threshold, min_count):
    """Compute coverage for one RMSD threshold."""
    mask = target["rmsd"] < threshold
    feature_filtered = feature.loc[mask]
    n_samples = int(mask.sum())

    counts = {}
    for g in gcn0_list:
        counts[g] = int((feature_filtered[g] > 0).sum())

    missing = [g for g in gcn0_list if counts[g] == 0]
    low_freq = [g for g in gcn0_list if 0 < counts[g] < min_count]
    supplement_missing = missing
    supplement_low = [g for g in low_freq if g not in singletons]

    return {
        "threshold": threshold,
        "min_count": min_count,
        "n_samples": n_samples,
        "counts": counts,
        "missing": missing,
        "low_freq": low_freq,
        "supplement_missing": supplement_missing,
        "supplement_low": supplement_low,
        "n_missing": len(missing),
        "n_low": len(low_freq),
    }


def resolve_tag(feature_path: str) -> str:
    """Derive output tag from feature filename.
    feature.parquet → init, feature_merged.parquet → merged, etc.
    """
    stem = os.path.splitext(os.path.basename(feature_path))[0]
    if stem == "feature":
        return "init"
    # Remove "feature_" prefix to get the tag
    return stem[len("feature_"):]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--min-count", type=int, default=None)
    parser.add_argument("--feature", default="feature.parquet")
    parser.add_argument("--target", default="target.parquet")
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "5", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features()
    gcn0_list = feat["gcn0"]
    singletons = set(feat["singletons"])
    if args.min_count is None:
        args.min_count = cfg["supplement"]["min_count"]
    active_thr = cfg["supplement"]["threshold"]

    tag = resolve_tag(args.feature)
    out_dir = os.path.join("supplement", "coverage", tag)
    os.makedirs(out_dir, exist_ok=True)
    log.info("Feature: %s  Target: %s  Tag: %s", args.feature, args.target, tag)

    feature = pd.read_parquet(args.feature)
    target = pd.read_parquet(args.target)

    thresholds = cfg["fitting"]["thresholds"]

    # Summary header
    log.info("%-10s %10s %8s %8s %8s",
             "threshold", "n_samples", "missing", "low", "low(-sing)")
    log.info("-" * 54)

    for thr in thresholds:
        result = analyze_one(feature, target, gcn0_list, singletons, thr, args.min_count)
        log.info("%-10s %10d %8d %8d %8d",
                 str(thr), result["n_samples"],
                 result["n_missing"], result["n_low"],
                 len(result["supplement_low"]))

        file_tag = f"rmsd_lt_{thr}".replace(".", "p")
        path = os.path.join(out_dir, f"{file_tag}.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=2)

        if thr == active_thr:
            with open(os.path.join(out_dir, "coverage.json"), "w") as f:
                json.dump(result, f, indent=2)
            # Backward-compat: active threshold also at supplement/coverage.json
            with open(os.path.join("supplement", "coverage.json"), "w") as f:
                json.dump(result, f, indent=2)

    log.info("Saved %d files to %s", len(thresholds) + 1, out_dir)

    # Detail for active threshold
    active = analyze_one(feature, target, gcn0_list, singletons, active_thr, args.min_count)
    log.info("")
    log.info("=== Active threshold %s: %d samples, %d missing, %d low ===",
             active_thr, active["n_samples"], active["n_missing"], active["n_low"])
    log.info("%-8s %10s %s", "GCN0", "molecules", "status")
    log.info("-" * 35)
    for g in gcn0_list:
        c = active["counts"][g]
        if c == 0:
            st = "MISSING"
        elif c < args.min_count:
            st = "LOW"
        else:
            st = ""
        log.info("%-8s %10d %s", g, c, st)
    log.info("Must supplement (missing): %s", active["supplement_missing"])
    log.info("Should supplement (low, excluding singletons): %s", active["supplement_low"])


if __name__ == "__main__":
    main()
