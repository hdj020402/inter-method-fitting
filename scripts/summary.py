"""
Print a summary table of fitting metrics. Run from a method pair directory.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/summary.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
from pathlib import Path
from config_loader import apply_logging_config, init_logging, log_header, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "4/11", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    thresholds = cfg["fitting"]["thresholds"]
    m1_name = cfg["databases"]["method1"]["name"]
    m2_name = cfg["databases"]["method2"]["name"]
    methods = ["atom", "atom_gcn0"]

    # Discover all result directories matching {m1}_to_{m2}* and {m2}_to_{m1}*
    directions = []
    for pattern in (f"{m1_name}_to_{m2_name}*", f"{m2_name}_to_{m1_name}*"):
        for p in sorted(Path().glob(pattern)):
            if p.is_dir():
                directions.append(p.name)
    if not directions:
        log.warning("No result directories found matching %s_to_%s",
                    m1_name, m2_name)

    headers = f"{'method':<12} {'threshold':<12} {'n_samples':<12} {'MAE':<12} {'RMSE':<12} {'R2':<12}"

    for direction in directions:
        log.info("")
        log.info("=== %s ===", direction)
        log.info(headers)
        log.info("-" * 72)
        for method in methods:
            for thr in thresholds:
                tag = f"rmsd_lt_{thr}".replace(".", "p")
                path = Path(direction) / method / tag / "fitting.json"
                if not path.exists():
                    continue
                with open(path) as f:
                    data = json.load(f)
                n_samples = data["n_samples"]
                metrics = data["metrics"]
                log.info("%-12s %-12s %-12s %-12.6f %-12.6f %-12.6f",
                         method, str(thr), str(n_samples),
                         metrics["MAE"], metrics["RMSE"], metrics["R2"])


if __name__ == "__main__":
    main()
