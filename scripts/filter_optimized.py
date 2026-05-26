"""
Filter optimized structures by RMSD against original FDQC structures.

Reads Gaussian log files from supplement/outputs/, extracts the optimized
geometry via log_to_xyz, computes RMSD against the original FDQC geometry,
and parses the final SCF energy from the log.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/filter_optimized.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

import pandas as pd
from rdkit.Chem import rdMolAlign
from gjftools import gjfdata
from mol_conversion import MemoryConverter
from config_loader import apply_logging_config, init_logging, log_header, load_config


def log_to_xyz(log_file: str, xyz_file: str):
    gd = gjfdata()
    gd.get_body_from_log(log_file)
    gd.write_xyz(xyz_file)


def parse_scf_energy(log_path: str) -> float | None:
    """Extract the last SCF Done energy from a Gaussian log file."""
    pattern = re.compile(r"SCF Done:\s*E\([^)]*\)\s*=\s*(-?[\d.]+(?:[eE][+-]?\d+)?)")
    last = None
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                last = float(m.group(1))
    return last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--outputs-dir", default="supplement/outputs")
    parser.add_argument("--candidates", default="supplement/candidates.json")
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "8", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    m1 = cfg["databases"]["method1"]
    m1_target = cfg["fitting"]["target_columns"]["method1_target"]

    if args.threshold is None:
        args.threshold = cfg["supplement"]["threshold"]

    with open(args.candidates) as f:
        candidates = json.load(f)

    candidate_indices = candidates["indices"]
    log.info("Candidate indices count: %d", len(candidate_indices))

    xyz_src_dir = Path(m1["structure_root"]) / "xyz"
    outputs_dir = Path(args.outputs_dir)

    fdqc_ids = pd.read_parquet(m1["identifiers"], columns=["index", "InChI"])
    fdqc_props = pd.read_parquet(m1["properties"], columns=["index", m1["target_col"]])
    fdqc_ids = fdqc_ids.merge(fdqc_props, on="index")
    inchi_map = dict(zip(fdqc_ids["index"], fdqc_ids["InChI"]))
    val_fdqc_map = dict(zip(fdqc_ids["index"], fdqc_ids[m1["target_col"]]))

    results = []
    for fdqc_index in candidate_indices:
        orig_xyz_path = xyz_src_dir / f"fd2024_{fdqc_index:012d}.xyz"
        log_path = outputs_dir / f"fd2024_{fdqc_index:012d}.log"

        if not log_path.exists():
            log.warning("  Skip fdqc_index=%d: log file not found at %s", fdqc_index, log_path)
            continue
        if not orig_xyz_path.exists():
            log.warning("  Skip fdqc_index=%d: original XYZ not found at %s", fdqc_index, orig_xyz_path)
            continue

        try:
            with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
                tmp_xyz = tmp.name
            log_to_xyz(str(log_path), tmp_xyz)

            with open(orig_xyz_path) as f:
                orig_mol = MemoryConverter.xyz_to_rdkit_mol(f.read(), total_charge=0)
            with open(tmp_xyz) as f:
                opt_mol = MemoryConverter.xyz_to_rdkit_mol(f.read(), total_charge=0)

            rmsd = rdMolAlign.GetBestRMS(orig_mol, opt_mol)
            opt_energy = parse_scf_energy(str(log_path))

        except Exception as e:
            log.error("  fdqc_index=%d: %s", fdqc_index, e)
            continue
        finally:
            Path(tmp_xyz).unlink(missing_ok=True)

        inchi = inchi_map.get(fdqc_index)
        val_method1 = val_fdqc_map.get(fdqc_index)

        results.append({
            "fdqc_index": fdqc_index,
            "inchi": inchi,
            "rmsd_opt": rmsd,
            m1_target: val_method1,
            "E_target": opt_energy,
        })
        status = "PASS" if rmsd < args.threshold else "FAIL"
        log.info("  fdqc_index=%d  rmsd=%.6f  E_target=%s  %s",
                 fdqc_index, rmsd, opt_energy, status)

    df = pd.DataFrame(results)
    n_pass = int((df["rmsd_opt"] < args.threshold).sum())
    log.info("Passed threshold %s: %d / %d", args.threshold, n_pass, len(df))

    out_path = Path("supplement/filter_result.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    log.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
