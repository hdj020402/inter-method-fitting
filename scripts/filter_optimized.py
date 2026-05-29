"""
Filter optimized structures by comparing optimized geometries from both methods.

Handles three scenarios:
  - has_data: read structure + energy from pre-computed parquet/XYZ
  - needs_compute: extract optimized geometry + energy from Gaussian log

RMSD is always computed between the two methods' structures (both at their
respective optimized geometries).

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
from config_loader import (apply_logging_config, has_data, init_logging,
                           load_config, log_header, needs_compute,
                           same_method_as_bank)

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


def read_structure(xyz_path: str, charge: int):
    """Read an XYZ file and return an RDKit molecule."""
    with open(xyz_path) as f:
        xyz_string = f.read()
        try:
            mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string, total_charge=charge)
        except Exception:
            mol = MemoryConverter.xyz_to_rdkit_mol(xyz_string)
        return mol


def get_method_data(method_db, sb, candidate_indices, log):
    """Pre-load data for a method.

    Falls back to structure_bank properties/XYZ when the method's
    computational level matches the bank's (no separate data needed).

    Returns:
        xyz_map: {index: xyz_path}
        energy_map: {index: energy}
        charge: int
        log_index: {index: log_path} (for needs_compute) or None
    """
    charge = method_db["charge"]
    energy_map = {}
    xyz_map = {}
    log_index = None
    display = method_db.get("label", method_db["name"])

    if has_data(method_db):
        idx_col = method_db["index_col"]
        props = pd.read_parquet(method_db["properties"],
                                columns=[idx_col, method_db["target_col"]])
        energy_map = dict(zip(props[idx_col], props[method_db["target_col"]]))
        xyz_pattern = str(Path(method_db["structure_root"]) / method_db["structure_pattern"])
        xyz_map = {idx: str(Path(xyz_pattern.format(index=idx)))
                   for idx in candidate_indices}
        log.info("  %s: has_data, loaded %d energies, %d structure paths",
                 display, len(energy_map), len(xyz_map))

    elif same_method_as_bank(method_db, sb):
        # Method has the same computational level as structure_bank —
        # use bank properties and structures directly.
        sb_props = pd.read_parquet(sb["properties"],
                                   columns=[sb["index_col"], sb["target_col"]])
        energy_map = dict(zip(sb_props[sb["index_col"]], sb_props[sb["target_col"]]))
        xyz_pattern = str(Path(sb["structure_root"]) / sb["structure_pattern"])
        xyz_map = {idx: str(Path(xyz_pattern.format(index=idx)))
                   for idx in candidate_indices}
        log.info("  %s: method matches structure_bank, using bank data (%d energies)",
                 display, len(energy_map))

    if needs_compute(method_db, sb):
        outputs_dir = Path("supplement") / "inputs" / display
        if outputs_dir.exists():
            log_index = build_log_index(outputs_dir)
            log.info("  %s: needs_compute, found %d log files in %s",
                     display, len(log_index), outputs_dir)
        else:
            log.warning("  %s: needs_compute, but outputs dir not found: %s",
                        display, outputs_dir)
            log_index = {}

    return xyz_map, energy_map, charge, log_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--candidates", default="supplement/candidates.json")
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "8", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    tc = cfg["fitting"]["target_columns"]
    sb = cfg["structure_bank"]
    m1 = cfg["databases"]["method1"]
    m2 = cfg["databases"]["method2"]

    # Process only the latest round's candidates (previous rounds already done)
    with open(args.candidates) as f:
        candidates_data = json.load(f)
    rounds = candidates_data.get("rounds", [])
    if not rounds:
        log.error("No rounds found in candidates.json")
        return
    current_round = rounds[-1]["round"]
    candidate_indices = sorted(rounds[-1].get("indices", []))
    log.info("Processing round %d: %d candidate indices", current_round, len(candidate_indices))

    # Load InChI from structure bank
    sb_ids = pd.read_parquet(sb["identifiers"],
                             columns=[sb["index_col"], sb["inchi_col"]])
    inchi_map = dict(zip(sb_ids[sb["index_col"]], sb_ids[sb["inchi_col"]]))

    # Pre-load method data
    m1_xyz_map, m1_energy_map, m1_charge, m1_log_index = \
        get_method_data(m1, sb, candidate_indices, log)
    m2_xyz_map, m2_energy_map, m2_charge, m2_log_index = \
        get_method_data(m2, sb, candidate_indices, log)

    m1_idx_col = tc["method1_index"]
    m2_idx_col = tc["method2_index"]
    m1_target_col = tc["method1_target"]
    m2_target_col = tc["method2_target"]

    results = []
    xyz_cache = {}  # (method_key, index) → RDKit mol

    for idx in candidate_indices:
        status = "ok"
        mols = {}
        energies = {}

        for method_key, method_db, xyz_map, energy_map, charge, log_idx, display in [
            ("method1", m1, m1_xyz_map, m1_energy_map, m1_charge, m1_log_index,
             m1.get("label", m1["name"])),
            ("method2", m2, m2_xyz_map, m2_energy_map, m2_charge, m2_log_index,
             m2.get("label", m2["name"])),
        ]:
            try:
                # Pre-loaded data (from method's own data or from bank)
                xyz_path = xyz_map.get(idx) if xyz_map else None
                energy = energy_map.get(idx) if energy_map else None

                if energy is not None and xyz_path is not None:
                    if not Path(xyz_path).exists():
                        status = "struct_miss"
                        log.warning("  Skip idx=%d: %s XYZ not found: %s", idx, display, xyz_path)
                        break
                    if (method_key, idx) not in xyz_cache:
                        xyz_cache[(method_key, idx)] = read_structure(xyz_path, charge)
                    mols[method_key] = xyz_cache[(method_key, idx)]
                    energies[method_key] = energy

                elif needs_compute(method_db, sb):
                    log_path = log_idx.get(idx) if log_idx else None
                    if log_path is None:
                        status = "log_miss"
                        log.warning("  Skip idx=%d: %s no log file found", idx, display)
                        break

                    with open(log_path) as f:
                        gauf = f.readlines()
                    if not gauprocess.get_termination(gauf):
                        status = "opt_fail"
                        log.warning("  Skip idx=%d: %s not Normal termination", idx, display)
                        break

                    opt_energy = gauprocess.get_sp_energy(gauf)
                    if opt_energy == -1.0:
                        status = "energy_fail"
                        log.warning("  Skip idx=%d: %s could not extract energy", idx, display)
                        break
                    energies[method_key] = opt_energy

                    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
                        tmp_xyz = tmp.name
                    try:
                        log_to_xyz(str(log_path), tmp_xyz)
                        mols[method_key] = read_structure(tmp_xyz, charge)
                    finally:
                        Path(tmp_xyz).unlink(missing_ok=True)

                else:
                    status = "no_data"
                    log.warning("  Skip idx=%d: %s no data source available", idx, display)
                    break

            except Exception as e:
                status = "error"
                log.error("  idx=%d %s: %s", idx, display, e)
                break

        if status != "ok":
            # Record failure
            inchi = inchi_map.get(idx)
            results.append({
                m1_idx_col: idx,
                m2_idx_col: idx,
                "inchi": inchi,
                m1_target_col: energies.get("method1"),
                m2_target_col: energies.get("method2"),
                "rmsd_opt": None,
                "status": status,
                "round": current_round,
            })
            continue

        # Compute RMSD between the two methods' optimized structures
        try:
            rmsd = rdMolAlign.GetBestRMS(mols["method1"], mols["method2"])
        except Exception as e:
            log.error("  idx=%d RMSD computation failed: %s", idx, e)
            rmsd = None
            status = "rmsd_fail"

        inchi = inchi_map.get(idx)
        results.append({
            m1_idx_col: idx,
            m2_idx_col: idx,
            "inchi": inchi,
            m1_target_col: energies.get("method1"),
            m2_target_col: energies.get("method2"),
            "rmsd_opt": rmsd,
            "status": status,
            "round": current_round,
        })

        if status == "ok":
            log.info("  idx=%d  rmsd=%.6f  E1=%.8f  E2=%.8f",
                     idx, rmsd, energies["method1"], energies["method2"])

    # Build results DataFrame
    if not results:
        log.warning("Round %d: no candidates to process", current_round)
        return
    new_df = pd.DataFrame(results)
    ok_count = int((new_df["status"] == "ok").sum())
    log.info("Round %d: %d ok / %d total", current_round, ok_count, len(new_df))

    # Append to existing filter_result if present
    out_path = Path("supplement/filter_result.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        # Remove rows from this round if re-running, then concat
        existing = existing[existing["round"] != current_round]
        merged = pd.concat([existing, new_df], ignore_index=True)
        merged.to_parquet(out_path)
        log.info("Appended to %s: %d total rows (%d rounds)",
                 out_path, len(merged), merged["round"].nunique())
    else:
        new_df.to_parquet(out_path)
        log.info("Saved to %s (%d rows)", out_path, len(new_df))

    # Status breakdown
    for st in new_df["status"].unique():
        cnt = int((new_df["status"] == st).sum())
        log.info("  status=%s: %d", st, cnt)


if __name__ == "__main__":
    main()
