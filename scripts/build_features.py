"""
Build feature and target parquet files from RMSD-matched molecule pairs.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/build_features.py --config ../../configs/<pair>.yaml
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gcn0-features", default=None,
                        help="Path to gcn0_features.json (default: auto-detect)")
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "2", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    m1 = cfg["databases"]["method1"]
    m2 = cfg["databases"]["method2"]
    tc = cfg["fitting"]["target_columns"]
    feat = load_gcn0_features(args.gcn0_features)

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

            tw.append({
                "inchi": inchi,
                tc["method1_index"]: int(row[tc["method1_index"]]),
                tc["method2_index"]: int(row[tc["method2_index"]]),
                "rmsd": float(row["rmsd"]),
                tc["method1_target"]: V1[row[tc["method1_index"]]],
                tc["method2_target"]: V2[row[tc["method2_index"]]],
            })

    log.info("Saved feature.parquet (%d columns)", len(feature_columns))
    log.info("Saved target.parquet (%d columns)", len(target_columns))


if __name__ == "__main__":
    main()
