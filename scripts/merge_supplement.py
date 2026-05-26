"""
Build feature and target parquet files for supplement data, and merge with
existing data. The supplement data comes from filter_result.parquet (step 8).

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/merge_supplement.py --config ../../configs/<pair>.yaml
"""

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from mol_conversion import GCNEncoder
from mlr import ParquetWriter
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


def count_atoms(inchi: str) -> dict[str, int]:
    formula = inchi.split("/")[1]
    pattern = r"([A-Z][a-z]*)(\d*)"
    result = {}
    for elem, count in re.findall(pattern, formula):
        result[elem] = int(count) if count else 1
    return result


def get_gcn0_counts(gcn0: list) -> defaultdict[str, int]:
    counts = defaultdict(int)
    counts.update(Counter(gcn0))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--supp-target-col", default="E_target",
                        help="Column in filter_result.parquet for the target method value")
    parser.add_argument("--filter-result", default="supplement/filter_result.parquet")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--gcn0-features", default=None)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "9", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    tc = cfg["fitting"]["target_columns"]
    feat = load_gcn0_features(args.gcn0_features)
    gcn0_list = feat["gcn0"]
    atom_list = feat["atoms"]

    m1_target = tc["method1_target"]
    m2_target = tc["method2_target"]

    if args.threshold is None:
        args.threshold = cfg["supplement"]["threshold"]

    # 1. Read filter result, keep only passing structures
    filter_df = pd.read_parquet(args.filter_result)
    log.info("Total candidates in filter result: %d", len(filter_df))

    mask = filter_df["rmsd_opt"] < args.threshold
    supp_df = filter_df.loc[mask].reset_index(drop=True)
    log.info("Passed RMSD < %s: %d", args.threshold, len(supp_df))

    if len(supp_df) == 0:
        log.warning("No structures passed the RMSD threshold. Nothing to merge.")
        return

    if args.supp_target_col not in supp_df.columns:
        log.error("Column '%s' not found. Available: %s",
                   args.supp_target_col, list(supp_df.columns))
        return
    if m1_target not in supp_df.columns:
        log.error("Column '%s' not found. Available: %s",
                   m1_target, list(supp_df.columns))
        return

    # 2. Determine target column structure from existing or fallback
    if Path("target.parquet").exists():
        existing_target = pd.read_parquet("target.parquet")
        target_columns = list(existing_target.columns)
        log.info("Existing target columns: %s", target_columns)
    else:
        target_columns = [
            "inchi", "fdqc_index", "rmsd",
            m1_target, m2_target,
        ]
        log.info("No existing target.parquet, using fallback columns: %s", target_columns)

    # 3. Build features and targets
    feature_columns = atom_list + gcn0_list
    supp_dir = Path("supplement")
    supp_dir.mkdir(parents=True, exist_ok=True)

    with ParquetWriter(
        str(supp_dir / "feature_supp.parquet"),
        columns=feature_columns,
        row_group_size=100_000,
        compression="snappy",
    ) as f_writer, ParquetWriter(
        str(supp_dir / "target_supp.parquet"),
        columns=target_columns,
        row_group_size=100_000,
        compression="snappy",
    ) as t_writer:
        for _, row in tqdm(supp_df.iterrows(), total=len(supp_df)):
            inchi = row["inchi"]
            if inchi is None or pd.isna(inchi):
                continue

            encoder = GCNEncoder.from_inchi(inchi)
            atom_counts = defaultdict(int)
            atom_counts.update(count_atoms(inchi))
            gcn0_counts = get_gcn0_counts(encoder.encodings["gcn0"])

            feature_row = {a: atom_counts[a] for a in atom_list}
            feature_row.update({g: gcn0_counts[g] for g in gcn0_list})
            f_writer.append(feature_row)

            target_row = {}
            for col in target_columns:
                if col == "inchi":
                    target_row[col] = inchi
                elif col == "rmsd":
                    target_row[col] = float(row["rmsd_opt"])
                elif col == m1_target:
                    target_row[col] = float(row[m1_target])
                elif col == m2_target:
                    target_row[col] = float(row[args.supp_target_col])
                elif col.endswith("_index"):
                    target_row[col] = int(row.get(col, -1))
                else:
                    target_row[col] = None
            t_writer.append(target_row)

    log.info("Saved supplement/feature_supp.parquet")
    log.info("Saved supplement/target_supp.parquet")

    # 4. Merge with existing data
    if args.no_merge:
        log.info("Skipping merge (--no-merge).")
        return

    for basename in ["feature", "target"]:
        existing_path = Path(f"{basename}.parquet")
        supp_path = supp_dir / f"{basename}_supp.parquet"

        if existing_path.exists():
            existing = pd.read_parquet(existing_path)
            supp = pd.read_parquet(supp_path)
            merged = pd.concat([existing, supp], ignore_index=True)
            merged.to_parquet(existing_path)
            log.info("Merged %s.parquet: %d + %d = %d",
                     basename, len(existing), len(supp), len(merged))
        else:
            shutil.copy2(str(supp_path), str(existing_path))
            log.info("Created %s.parquet from supplement (%d rows)",
                     basename, len(supp_df))

    log.info("Done.")


if __name__ == "__main__":
    main()
