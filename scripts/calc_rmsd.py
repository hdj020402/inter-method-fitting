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
from tqdm import tqdm
from mol_conversion import MemoryConverter, set_log_level
set_log_level("none")
from config_loader import apply_logging_config, has_data, init_logging, log_header, load_config


def read_structure(xyz_path: str, charge: int):
    with open(xyz_path) as f:
        xyz_string = f.read()
        try:
            mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string, total_charge=charge)
        except Exception as e:
            mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string)
        return mol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "1", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    m1 = cfg["databases"]["method1"]
    m2 = cfg["databases"]["method2"]

    if not has_data(m1) or not has_data(m2):
        log.error("calc_rmsd requires both methods to have pre-computed data. "
                  "Use find_candidates + filter_optimized for scenarios without pre-computed data.")
        return
    tc = cfg["fitting"]["target_columns"]

    m1_db = pd.read_parquet(m1["identifiers"], columns=[m1["index_col"], m1["inchi_col"]])
    m2_db = pd.read_parquet(m2["identifiers"], columns=[m2["index_col"], m2["inchi_col"]])

    m1_indices = set(m1_db[m1["index_col"]])
    m2_indices = set(m2_db[m2["index_col"]])

    common_inchis = sorted(set(m1_db[m1["inchi_col"]]).intersection(set(m2_db[m2["inchi_col"]])))
    log.info("Found %d common InChI strings out of %d (method1) x %d (method2)",
             len(common_inchis), len(m1_indices), len(m2_indices))

    m1_pattern = str(Path(m1["structure_root"]) / m1["structure_pattern"])
    m2_pattern = str(Path(m2["structure_root"]) / m2["structure_pattern"])

    result = defaultdict(list)
    for inchi in tqdm(common_inchis):
        m1_rows = m1_db[m1_db[m1["inchi_col"]] == inchi]
        m2_rows = m2_db[m2_db[m2["inchi_col"]] == inchi]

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
            log.error("  InChI=%s: %s", inchi, e)

    df = pd.DataFrame(result)
    df.to_parquet("rmsd.parquet")
    log.info("Saved rmsd.parquet (%d rows)", len(df))


if __name__ == "__main__":
    main()
