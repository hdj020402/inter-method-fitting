"""
Print a summary table of fitting metrics. Discovers all result directories
by scanning for correction/<pair>/<tag>/ and prediction/<pair>/<tag>/ patterns.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/summary.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
from pathlib import Path
from config_loader import apply_logging_config, init_logging, log_header, load_config


def _label(db: dict) -> str:
    return db.get("label", db["name"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "4/12", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    thresholds = cfg["fitting"]["thresholds"]
    m1_label = _label(cfg["databases"]["method1"])
    m2_label = _label(cfg["databases"]["method2"])
    methods = ["atom", "atom_gcn0"]

    rows = []
    for mode in ("correction", "prediction"):
        mode_dir = Path(mode)
        if not mode_dir.is_dir():
            continue
        for pair_pattern in (f"{m1_label}_to_{m2_label}", f"{m2_label}_to_{m1_label}"):
            pair_dir = mode_dir / pair_pattern
            if not pair_dir.is_dir():
                continue
            for run_dir in sorted(pair_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                run_tag = run_dir.name
                for method in methods:
                    for thr in thresholds:
                        thr_tag = f"rmsd_lt_{thr}".replace(".", "p")
                        path = run_dir / method / thr_tag / "fitting.json"
                        if not path.exists():
                            continue
                        with open(path) as f:
                            data = json.load(f)
                        n_samples = data["n_samples"]
                        metrics = data["metrics"]
                        rows.append((mode, pair_pattern, run_tag, method, thr, n_samples,
                                     metrics["MAE"], metrics["RMSE"], metrics["R2"]))

    if not rows:
        log.warning("No fitting results found")
        return

    headers = f"{'method':<12} {'threshold':<12} {'n_samples':<12} {'MAE':<12} {'RMSE':<12} {'R2':<12}"
    last_header = None

    for mode, pair_dir, run_tag, method, thr, n, mae, rmse, r2 in rows:
        header = (mode, pair_dir, run_tag)
        if header != last_header:
            log.info("")
            log.info("=== %s / %s / %s ===", mode, pair_dir, run_tag)
            log.info(headers)
            log.info("-" * 72)
            last_header = header
        log.info("%-12s %-12s %-12s %-12.6f %-12.6f %-12.6f",
                 method, str(thr), str(n), mae, rmse, r2)


if __name__ == "__main__":
    main()
