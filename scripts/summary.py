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
    dir_prefix = f"{cfg['databases']['method1']['name']}_to_{cfg['databases']['method2']['name']}"
    methods = ["atom", "atom_gcn0"]

    log.info("%-12s %-12s %-12s %-12s %-12s %-12s",
             "method", "threshold", "n_samples", "MAE", "RMSE", "R2")
    log.info("-" * 72)

    for method in methods:
        for thr in thresholds:
            tag = f"rmsd_lt_{thr}".replace(".", "p")
            path = Path(dir_prefix) / method / tag / "fitting.json"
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
