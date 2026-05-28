"""
Find FDQC candidate structures containing missing or low-frequency GCN0 features,
and generate Gaussian input files (.gjf) for external geometry optimization.

The number of candidates per GCN0 is auto-determined as 2x the minimum molecule
count among well-covered GCN0s in the coverage.json.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/find_candidates.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
from pathlib import Path

from gjftools import gjfdata
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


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

    active_thr = cfg["supplement"]["threshold"]
    thr_tag = f"rmsd_lt_{active_thr}".replace(".", "p")
    coverage_path = f"supplement/coverage/init/{thr_tag}.json"

    model_file = cfg["supplement"]["model_file"]
    gcn0_index_path = cfg["supplement"]["gcn0_index"]
    src_db = cfg["databases"][cfg["supplement"]["source_db"]]
    xyz_pattern = str(Path(src_db["structure_root"]) / src_db["structure_pattern"])

    with open(coverage_path) as f:
        coverage = json.load(f)

    num_per_gcn0 = auto_num_per_gcn0(coverage)
    log.info("Auto num_per_gcn0 = %d (2x min well-covered count)", num_per_gcn0)

    target_gcn0s = coverage["supplement_missing"] + coverage["supplement_low"]
    log.info("Target GCN0s (%d): %s", len(target_gcn0s), target_gcn0s)

    with open(gcn0_index_path) as f:
        gcn0_index = json.load(f)

    gjf_dst_dir = Path("supplement/inputs")
    gjf_dst_dir = Path("supplement/inputs")
    gjf_dst_dir.mkdir(parents=True, exist_ok=True)

    candidates = {}
    indices = set()

    for gcn0 in target_gcn0s:
        if gcn0 not in gcn0_index:
            log.warning("  %s not found in gcn0_index.json", gcn0)
            continue
        available = gcn0_index[gcn0]
        selected = available[:num_per_gcn0]
        candidates[gcn0] = selected

        for fdqc_index in selected:
            gjf_path = gjf_dst_dir / f"suppl_{fdqc_index:012d}.gjf"
            if gjf_path.exists():
                indices.add(fdqc_index)
                continue
            xyz_path = Path(xyz_pattern.format(index=fdqc_index))
            if not xyz_path.exists():
                log.warning("  XYZ not found: %s", xyz_path)
                continue
            try:
                xyz_to_gjf(str(xyz_path), model_file, str(gjf_path))
                indices.add(fdqc_index)
            except Exception as e:
                log.error("  fdqc_index=%d: %s", fdqc_index, e)

        cnt = sum(1 for i in selected if i in indices)
        log.info("  %s: %d/%d gjf generated (%s)",
                 gcn0, cnt, len(selected),
                 "singleton" if gcn0 in singletons else f"target {num_per_gcn0}")

    log.info("Total .gjf files generated: %d in %s", len(indices), gjf_dst_dir)

    out = {
        "num_per_gcn0": num_per_gcn0,
        "target_gcn0s": target_gcn0s,
        "candidates": candidates,
        "indices": sorted(indices),
    }
    out_path = Path("supplement/candidates.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
