"""
Compute per-conformer RMSD between two databases by matching molecules via InChI.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/calc_rmsd.py --config ../../configs/<pair>.yaml
"""

import argparse
import pandas as pd
from pathlib import Path
from collections import defaultdict
from rdkit.Chem import rdMolAlign
from mol_conversion import MemoryConverter
from config_loader import load_config


def read_structure(xyz_path: str, charge: int):
    with open(xyz_path) as f:
        return MemoryConverter.xyz_to_rdkit_mol(f.read(), total_charge=charge)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    m1 = cfg["databases"]["method1"]
    m2 = cfg["databases"]["method2"]
    tc = cfg["fitting"]["target_columns"]

    m1_db = pd.read_parquet(m1["identifiers"], columns=[m1["index_col"], m1["inchi_col"]])
    m2_db = pd.read_parquet(m2["identifiers"], columns=[m2["index_col"], m2["inchi_col"]])

    m1_indices = set(m1_db[m1["index_col"]])
    m2_indices = set(m2_db[m2["index_col"]])

    common_inchis = sorted(set(m1_db[m1["inchi_col"]]).intersection(set(m2_db[m2["inchi_col"]])))
    print(f"Found {len(common_inchis)} common InChI strings out of "
          f"{len(m1_indices)} (method1) x {len(m2_indices)} (method2)")

    m1_pattern = str(Path(m1["structure_root"]) / m1["structure_pattern"])
    m2_pattern = str(Path(m2["structure_root"]) / m2["structure_pattern"])

    result = defaultdict(list)
    n = len(common_inchis)
    for i, inchi in enumerate(common_inchis):
        m1_rows = m1_db[m1_db[m1["inchi_col"]] == inchi]
        m2_rows = m2_db[m2_db[m2["inchi_col"]] == inchi]
        print(f"{i+1}/{n}  InChI: {inchi}  ({len(m1_rows)} x {len(m2_rows)} conformers)")

        try:
            for _, r1 in m1_rows.iterrows():
                m1_idx = r1[m1["index_col"]]
                m1_path = m1_pattern.format(index=m1_idx, fmt=m1.get("structure_format", "xyz"))
                m1_mol = read_structure(m1_path, m1["charge"])
                for _, r2 in m2_rows.iterrows():
                    m2_idx = r2[m2["index_col"]]
                    m2_path = m2_pattern.format(index=m2_idx, fmt=m2.get("structure_format", "xyz"))
                    m2_mol = read_structure(m2_path, m2["charge"])
                    rmsd = rdMolAlign.GetBestRMS(m1_mol, m2_mol)
                    result["inchi"].append(inchi)
                    result[tc["method1_index"]].append(m1_idx)
                    result[tc["method2_index"]].append(m2_idx)
                    result["rmsd"].append(rmsd)
        except Exception as e:
            print(f"  Error: {e}")

    df = pd.DataFrame(result)
    df.to_parquet("rmsd.parquet")
    print(f"Saved rmsd.parquet ({len(df)} rows)")


if __name__ == "__main__":
    main()
