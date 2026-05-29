"""
Build feature and target parquet files from RMSD-matched molecule pairs, or
directly from filter_result.parquet (scenarios B/C where one or both methods
lack pre-computed data).

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/build_features.py --config ../../configs/<pair>.yaml
    python ../../scripts/build_features.py --config ... --from-filter-result
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from mol_conversion import GCNEncoder
from mlr import ParquetWriter
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


def count_atoms(inchi: str) -> dict[str, int]:
    formula = inchi.split("/")[1]
    pat = r"([A-Z][a-z]*)(\d*)"
    result = {}
    for elem, count in re.findall(pat, formula):
        result[elem] = int(count) if count else 1
    return result


def build_from_rmsd(cfg, feat, log):
    """Scenario A: build features from rmsd.parquet + both databases' properties."""
    m1 = cfg["databases"]["method1"]
    m2 = cfg["databases"]["method2"]
    tc = cfg["fitting"]["target_columns"]

    atom_list = feat["atoms"]
    gcn0_list = feat["gcn0"]

    rmsd_db = pd.read_parquet("rmsd.parquet")
    rmsd_db = rmsd_db.loc[
        rmsd_db.groupby("inchi")["rmsd"].idxmin()
    ].reset_index(drop=True)
    log.info("Unique InChIs after min-RMSD dedup: %d", len(rmsd_db))

    m1_props = pd.read_parquet(m1["properties"],
                               columns=[m1["index_col"], m1["target_col"]])
    m2_props = pd.read_parquet(m2["properties"],
                               columns=[m2["index_col"], m2["target_col"]])

    V1 = dict(zip(m1_props[m1["index_col"]], m1_props[m1["target_col"]]))
    V2 = dict(zip(m2_props[m2["index_col"]], m2_props[m2["target_col"]]))

    feature_columns = atom_list + gcn0_list
    target_columns = [
        "inchi", tc["method1_index"], tc["method2_index"], "rmsd",
        tc["method1_target"], tc["method2_target"],
    ]

    with (ParquetWriter("feature.parquet", columns=feature_columns,
                        row_group_size=100_000, compression="snappy") as fw,
          ParquetWriter("target.parquet", columns=target_columns,
                        row_group_size=100_000, compression="snappy") as tw):
        for _, row in tqdm(rmsd_db.iterrows(), total=len(rmsd_db)):
            inchi = row["inchi"]
            encoder = GCNEncoder.from_inchi(inchi)
            atom_counts = defaultdict(int)
            atom_counts.update(count_atoms(inchi))
            gcn0_counts = defaultdict(int)
            gcn0_counts.update(Counter(encoder.encodings["gcn0"]))

            feat_row = {a: atom_counts[a] for a in atom_list}
            feat_row.update({g: gcn0_counts[g] for g in gcn0_list})
            fw.append(feat_row)

            m1_idx = int(row[tc["method1_index"]])
            m2_idx = int(row[tc["method2_index"]])
            e1 = V1.get(m1_idx)
            e2 = V2.get(m2_idx)
            if e1 is None:
                log.warning("  energy not found for %s index %d in method1 properties",
                            tc["method1_index"], m1_idx)
            if e2 is None:
                log.warning("  energy not found for %s index %d in method2 properties",
                            tc["method2_index"], m2_idx)

            tw.append({
                "inchi": inchi,
                tc["method1_index"]: m1_idx,
                tc["method2_index"]: m2_idx,
                "rmsd": float(row["rmsd"]),
                tc["method1_target"]: e1,
                tc["method2_target"]: e2,
            })

    log.info("Saved feature.parquet (%d columns)", len(feature_columns))
    log.info("Saved target.parquet (%d columns)", len(target_columns))


def build_from_filter_result(cfg, feat, log):
    """Scenarios B/C: build features directly from filter_result.parquet."""
    tc = cfg["fitting"]["target_columns"]

    atom_list = feat["atoms"]
    gcn0_list = feat["gcn0"]

    fr = pd.read_parquet("supplement/filter_result.parquet")
    fr = fr[fr["status"] == "ok"].reset_index(drop=True)
    log.info("filter_result rows with status=ok: %d", len(fr))

    if len(fr) == 0:
        log.error("No rows with status=ok in filter_result.parquet")
        return

    # Deduplicate by InChI, keeping min RMSD
    fr = fr.loc[
        fr.groupby("inchi")["rmsd_opt"].idxmin()
    ].reset_index(drop=True)
    log.info("Unique InChIs after min-RMSD dedup: %d", len(fr))

    feature_columns = atom_list + gcn0_list
    m1_idx_col = tc["method1_index"]
    m2_idx_col = tc["method2_index"]
    m1_target_col = tc["method1_target"]
    m2_target_col = tc["method2_target"]

    target_columns = [
        "inchi", m1_idx_col, m2_idx_col, "rmsd",
        m1_target_col, m2_target_col,
    ]

    with (ParquetWriter("feature.parquet", columns=feature_columns,
                        row_group_size=100_000, compression="snappy") as fw,
          ParquetWriter("target.parquet", columns=target_columns,
                        row_group_size=100_000, compression="snappy") as tw):
        for _, row in tqdm(fr.iterrows(), total=len(fr)):
            inchi = row["inchi"]
            encoder = GCNEncoder.from_inchi(inchi)
            atom_counts = defaultdict(int)
            atom_counts.update(count_atoms(inchi))
            gcn0_counts = defaultdict(int)
            gcn0_counts.update(Counter(encoder.encodings["gcn0"]))

            feat_row = {a: atom_counts[a] for a in atom_list}
            feat_row.update({g: gcn0_counts[g] for g in gcn0_list})
            fw.append(feat_row)

            tw.append({
                "inchi": inchi,
                m1_idx_col: int(row[m1_idx_col]),
                m2_idx_col: int(row[m2_idx_col]),
                "rmsd": float(row["rmsd_opt"]),
                m1_target_col: float(row[m1_target_col]),
                m2_target_col: float(row[m2_target_col]),
            })

    log.info("Saved feature.parquet (%d columns)", len(feature_columns))
    log.info("Saved target.parquet (%d columns)", len(target_columns))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gcn0-features", default=None,
                        help="Path to gcn0_features.json (default: auto-detect)")
    parser.add_argument("--from-filter-result", action="store_true",
                        help="Build from supplement/filter_result.parquet instead of rmsd.parquet")
    args = parser.parse_args()

    log = init_logging()
    step = "9" if args.from_filter_result else "2"
    log_header(log, step, args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features(args.gcn0_features or cfg.get("gcn0_features"))

    if args.from_filter_result:
        build_from_filter_result(cfg, feat, log)
    else:
        build_from_rmsd(cfg, feat, log)


if __name__ == "__main__":
    main()
