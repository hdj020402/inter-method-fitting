"""
Find candidate structures from the structure bank containing missing or
low-frequency GCN0 features, and generate Gaussian input files (.gjf) for
external geometry optimization.

Supports multiple methods that need computation — .gjf files go into
supplement/inputs/<method_key>/ subdirectories.

Iteration-safe: reads candidates.json to exclude previously tried indices.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/find_candidates.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
from pathlib import Path

from gjftools import gjfdata
from config_loader import (apply_logging_config, init_logging, log_header,
                           load_config, load_gcn0_features, needs_compute,
                           same_method_as_bank)


def xyz_to_gjf(xyz_file: str, model_file: str, gjf_file: str):
    gd = gjfdata()
    gd.get_body_from_xyz(xyz_file)
    gd.get_model_file(model_file)
    gd.write_gjf(gjf_file, need_chk=False)


def auto_num_per_gcn0(coverage: dict) -> int:
    """Return 2x the minimum count among non-missing, non-low-freq GCN0s."""
    counts = coverage["counts"]
    min_count = coverage.get("min_count", 5)
    well_covered = [
        c for g, c in counts.items()
        if c > 0 and c >= min_count
    ]
    if not well_covered:
        print("Warning: no well-covered GCN0s found, using default 10")
        return 10
    return min(well_covered) * 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "6", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features()
    singletons = set(feat["singletons"])
    all_gcn0s = feat["gcn0"]
    sb = cfg["structure_bank"]

    # Determine which methods need Gaussian computation.
    # A method does NOT need computation if its data comes from the same
    # source as structure_bank (it already has properties for all bank molecules).
    compute_methods = []
    for db_key in ("method1", "method2"):
        db = cfg["databases"][db_key]
        if needs_compute(db, sb):
            compute_methods.append((db_key, db))
        elif db.get("model_file") and same_method_as_bank(db, sb):
            log.info("%s: model_file ignored (method matches structure_bank: %s)",
                     db_key, db["method"])

    if not compute_methods:
        log.error("No method needs Gaussian computation for supplement.")
        return
    log.info("Methods needing computation: %s",
             [k for k, _ in compute_methods])

    # Determine gcn0_per_type and target GCN0s
    gcn0_per_type = cfg["supplement"]["gcn0_per_type"]
    target_gcn0s = []

    if gcn0_per_type is None:
        active_thr = cfg["supplement"]["threshold"]
        thr_tag = f"rmsd_lt_{active_thr}".replace(".", "p")
        coverage_path = Path("supplement/coverage/init") / f"{thr_tag}.json"
        if coverage_path.exists():
            with open(coverage_path) as f:
                coverage = json.load(f)
            gcn0_per_type = auto_num_per_gcn0(coverage)
            target_gcn0s = coverage["supplement_missing"] + coverage["supplement_low"]
            log.info("gcn0_per_type auto-calculated: %d (2x min well-covered)", gcn0_per_type)
            log.info("Target GCN0s from coverage (%d): %s", len(target_gcn0s), target_gcn0s)
        else:
            log.error("No coverage data at %s and gcn0_per_type not set. "
                      "Cannot determine supplement targets.", coverage_path)
            return
    else:
        target_gcn0s = [g for g in all_gcn0s if g not in singletons]
        log.info("gcn0_per_type from config: %d", gcn0_per_type)
        log.info("Target GCN0s (all non-singleton, %d): %s", len(target_gcn0s), target_gcn0s)

    # Load previously tried indices
    candidates_path = Path("supplement/candidates.json")
    tried_indices = set()
    old_rounds = []
    if candidates_path.exists():
        with open(candidates_path) as f:
            old_data = json.load(f)
        old_rounds = old_data.get("rounds", [])
        for rd in old_rounds:
            tried_indices.update(rd.get("indices", []))
        log.info("Previously tried indices: %d (from %d rounds)",
                 len(tried_indices), len(old_rounds))
    round_num = len(old_rounds) + 1

    # Load GCN0 index from structure bank
    gcn0_index_path = cfg["structure_bank"]["gcn0_index"]
    with open(gcn0_index_path) as f:
        gcn0_index = json.load(f)

    # Structure bank XYZ pattern
    sb = cfg["structure_bank"]
    xyz_pattern = str(Path(sb["structure_root"]) / sb["structure_pattern"])

    # Select candidates, excluding tried
    candidates = {}
    all_indices = set()

    for gcn0 in target_gcn0s:
        if gcn0 not in gcn0_index:
            log.warning("  %s not found in gcn0_index.json", gcn0)
            continue
        available = [i for i in gcn0_index[gcn0] if i not in tried_indices]
        selected = available[:gcn0_per_type]
        candidates[gcn0] = selected
        all_indices.update(selected)

    log.info("Selected %d unique candidate indices for round %d", len(all_indices), round_num)

    # Generate .gjf for each compute method
    for method_key, method_db in compute_methods:
        gjf_dir = Path("supplement") / "inputs" / method_key
        gjf_dir.mkdir(parents=True, exist_ok=True)
        model_file = method_db["model_file"]
        generated = 0

        for idx in sorted(all_indices):
            gjf_path = gjf_dir / f"suppl_{idx:012d}.gjf"
            if gjf_path.exists():
                continue
            xyz_path = Path(xyz_pattern.format(index=idx))
            if not xyz_path.exists():
                log.warning("  XYZ not found: %s", xyz_path)
                continue
            try:
                xyz_to_gjf(str(xyz_path), model_file, str(gjf_path))
                generated += 1
            except Exception as e:
                log.error("  idx=%d: %s", idx, e)

        log.info("  %s: %d .gjf files in %s", method_key, generated, gjf_dir)

    total_gjf = sum(1 for d in [Path("supplement/inputs") / k
                                for k, _ in compute_methods]
                    if d.exists() for _ in d.iterdir())
    log.info("Total .gjf files: %d", sum(
        len(list((Path("supplement/inputs") / k).glob("*.gjf")))
        for k, _ in compute_methods
        if (Path("supplement/inputs") / k).exists()
    ))

    # Write candidates.json (rounds-based append)
    new_round = {
        "round": round_num,
        "num_per_gcn0": gcn0_per_type,
        "target_gcn0s": target_gcn0s,
        "candidates": candidates,
        "indices": sorted(all_indices),
    }
    old_rounds.append(new_round)
    with open(candidates_path, "w") as f:
        json.dump({"rounds": old_rounds}, f, indent=2)
    log.info("Saved round %d to %s", round_num, candidates_path)


if __name__ == "__main__":
    main()
