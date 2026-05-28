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
import tempfile
from pathlib import Path

import pandas as pd
from rdkit.Chem import rdMolAlign
from gjftools import gjfdata, gauprocess
from mol_conversion import MemoryConverter
from config_loader import apply_logging_config, init_logging, log_header, load_config


def log_to_xyz(log_file: str, xyz_file: str):
    gd = gjfdata()
    gd.get_body_from_log(log_file)
    gd.write_xyz(xyz_file)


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
    tc = cfg["fitting"]["target_columns"]
    src_key = cfg["supplement"]["source_db"]
    src_db = cfg["databases"][src_key]
    src_target = tc[f"{src_key}_target"]

    if args.threshold is None:
        args.threshold = cfg["supplement"]["threshold"]

    with open(args.candidates) as f:
        candidates = json.load(f)

    candidate_indices = candidates["indices"]
    log.info("Candidate indices count: %d", len(candidate_indices))

    xyz_pattern = str(Path(src_db["structure_root"]) / src_db["structure_pattern"])
    outputs_dir = Path(args.outputs_dir)

    src_ids = pd.read_parquet(src_db["identifiers"], columns=["index", "InChI"])
    src_props = pd.read_parquet(src_db["properties"], columns=["index", src_db["target_col"]])
    src_ids = src_ids.merge(src_props, on="index")
    inchi_map = dict(zip(src_ids["index"], src_ids["InChI"]))
    val_src_map = dict(zip(src_ids["index"], src_ids[src_db["target_col"]]))

    results = []
    for fdqc_index in candidate_indices:
        orig_xyz_path = Path(xyz_pattern.format(index=fdqc_index))
        log_path = outputs_dir / f"suppl_{fdqc_index:012d}.log"

        if not log_path.exists():
            log.warning("  Skip fdqc_index=%d: log file not found at %s", fdqc_index, log_path)
            continue
        if not orig_xyz_path.exists():
            log.warning("  Skip fdqc_index=%d: original XYZ not found at %s", fdqc_index, orig_xyz_path)
            continue

        try:
            with open(log_path) as f:
                gauf = f.readlines()

            if not gauprocess.get_termination(gauf):
                log.warning("  Skip fdqc_index=%d: not Normal termination", fdqc_index)
                continue

            opt_energy = gauprocess.get_sp_energy(gauf)
            if opt_energy == -1.0:
                log.warning("  fdqc_index=%d: could not extract energy from log", fdqc_index)

            with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
                tmp_xyz = tmp.name
            log_to_xyz(str(log_path), tmp_xyz)

            with open(orig_xyz_path) as f:
                orig_mol = MemoryConverter.xyz_to_rdkit_mol(f.read(), total_charge=0)
            with open(tmp_xyz) as f:
                opt_mol = MemoryConverter.xyz_to_rdkit_mol(f.read(), total_charge=0)

            rmsd = rdMolAlign.GetBestRMS(orig_mol, opt_mol)

        except Exception as e:
            log.error("  fdqc_index=%d: %s", fdqc_index, e)
            continue
        finally:
            Path(tmp_xyz).unlink(missing_ok=True)

        inchi = inchi_map.get(fdqc_index)
        val_src = val_src_map.get(fdqc_index)

        results.append({
            "fdqc_index": fdqc_index,
            "inchi": inchi,
            "rmsd_opt": rmsd,
            src_target: val_src,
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
