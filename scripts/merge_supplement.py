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
from config_loader import load_config, load_gcn0_features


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

    cfg = load_config(args.config)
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
    print(f"Total candidates in filter result: {len(filter_df)}")

    mask = filter_df["rmsd_opt"] < args.threshold
    supp_df = filter_df.loc[mask].reset_index(drop=True)
    print(f"Passed RMSD < {args.threshold}: {len(supp_df)}")

    if len(supp_df) == 0:
        print("No structures passed the RMSD threshold. Nothing to merge.")
        return

    if args.supp_target_col not in supp_df.columns:
        print(f"Error: column '{args.supp_target_col}' not found. "
              f"Available: {list(supp_df.columns)}")
        return
    if m1_target not in supp_df.columns:
        print(f"Error: column '{m1_target}' not found. "
              f"Available: {list(supp_df.columns)}")
        return

    # 2. Determine target column structure from existing or fallback
    if Path("target.parquet").exists():
        existing_target = pd.read_parquet("target.parquet")
        target_columns = list(existing_target.columns)
        print(f"Existing target columns: {target_columns}")
    else:
        target_columns = [
            "inchi", "fdqc_index", "rmsd",
            m1_target, m2_target,
        ]
        print(f"No existing target.parquet, using fallback columns: {target_columns}")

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

    print(f"Saved supplement/feature_supp.parquet")
    print(f"Saved supplement/target_supp.parquet")

    # 4. Merge with existing data
    if args.no_merge:
        print("Skipping merge (--no-merge).")
        return

    for basename in ["feature", "target"]:
        existing_path = Path(f"{basename}.parquet")
        supp_path = supp_dir / f"{basename}_supp.parquet"

        if existing_path.exists():
            existing = pd.read_parquet(existing_path)
            supp = pd.read_parquet(supp_path)
            merged = pd.concat([existing, supp], ignore_index=True)
            merged.to_parquet(existing_path)
            print(f"Merged {basename}.parquet: {len(existing)} + {len(supp)} = {len(merged)}")
        else:
            shutil.copy2(str(supp_path), str(existing_path))
            print(f"Created {basename}.parquet from supplement ({len(supp_df)} rows)")

    print("Done.")


if __name__ == "__main__":
    main()
