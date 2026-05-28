"""
Filter optimized structures by RMSD against original FDQC structures.

Scans supplement/inputs/<task_id>/ for Gaussian log files, extracts the
optimized geometry via log_to_xyz, computes RMSD against the original
geometry, and parses the final SCF energy from the log.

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
from gjftools import gjfdata, gauprocess
from mol_conversion import MemoryConverter
from config_loader import apply_logging_config, init_logging, log_header, load_config

LOG_PATTERN = re.compile(r"suppl_(\d+)\.log$")


def log_to_xyz(log_file: str, xyz_file: str):
    gd = gjfdata()
    gd.get_body_from_log(log_file)
    gd.write_xyz(xyz_file)


def build_log_index(logs_dir: Path) -> dict[int, Path]:
    """Scan logs_dir recursively and return {index: log_path}."""
    index = {}
    for log_path in logs_dir.rglob("*.log"):
        m = LOG_PATTERN.search(log_path.name)
        if m:
            index[int(m.group(1))] = log_path
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--logs-dir", default="supplement/inputs")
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

    with open(args.candidates) as f:
        candidates = json.load(f)

    candidate_indices = candidates["indices"]
    log.info("Candidate indices count: %d", len(candidate_indices))

    xyz_pattern = str(Path(src_db["structure_root"]) / src_db["structure_pattern"])

    logs_dir = Path(args.logs_dir)
    log_index = build_log_index(logs_dir)
    log.info("Found %d log files under %s", len(log_index), logs_dir)

    idx_col = src_db["index_col"]
    inchi_col = src_db["inchi_col"]
    src_ids = pd.read_parquet(src_db["identifiers"], columns=[idx_col, inchi_col])
    src_props = pd.read_parquet(src_db["properties"], columns=[idx_col, src_db["target_col"]])
    src_ids = src_ids.merge(src_props, on=idx_col)
    inchi_map = dict(zip(src_ids[idx_col], src_ids[inchi_col]))
    val_src_map = dict(zip(src_ids[idx_col], src_ids[src_db["target_col"]]))
    src_index_col = tc[f"{src_key}_index"]
    structure_charge = src_db["charge"]

    results = []
    for fdqc_index in candidate_indices:
        orig_xyz_path = Path(xyz_pattern.format(index=fdqc_index))
        log_path = log_index.get(fdqc_index)

        if log_path is None:
            log.warning("  Skip fdqc_index=%d: no log file found", fdqc_index)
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
                xyz_string = f.read()
                try:
                    orig_mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string, total_charge=structure_charge)
                except Exception as e:
                    orig_mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string)
            with open(tmp_xyz) as f:
                xyz_string = f.read()
                try:
                    opt_mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string, total_charge=structure_charge)
                except Exception as e:
                    opt_mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string)

            rmsd = rdMolAlign.GetBestRMS(orig_mol, opt_mol)

        except Exception as e:
            log.error("  fdqc_index=%d: %s", fdqc_index, e)
            continue
        finally:
            Path(tmp_xyz).unlink(missing_ok=True)

        inchi = inchi_map.get(fdqc_index)
        val_src = val_src_map.get(fdqc_index)

        results.append({
            src_index_col: fdqc_index,
            "inchi": inchi,
            "rmsd_opt": rmsd,
            src_target: val_src,
            "E_target": opt_energy,
        })
        log.info("  fdqc_index=%d  rmsd=%.6f  E_target=%s",
                 fdqc_index, rmsd, opt_energy)

    df = pd.DataFrame(results)
    log.info("Successfully processed: %d / %d candidates", len(df), len(candidate_indices))

    out_path = Path("supplement/filter_result.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    log.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
