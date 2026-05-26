"""
Print a summary table of fitting metrics. Run from a method pair directory.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/summary.py --config ../../configs/<pair>.yaml
"""

import argparse
import json
from pathlib import Path
from config_loader import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    thresholds = cfg["fitting"]["thresholds"]
    dir_prefix = f"{cfg['databases']['method1']['name']}_to_{cfg['databases']['method2']['name']}"
    methods = ["atom", "atom_gcn0"]

    print(f"{'method':<12} {'threshold':<12} {'n_samples':<12} {'MAE':<12} {'RMSE':<12} {'R2':<12}")
    print("-" * 72)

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
            print(f"{method:<12} {thr:<12} {n_samples:<12} "
                  f"{metrics['MAE']:<12.6f} {metrics['RMSE']:<12.6f} {metrics['R2']:<12.6f}")


if __name__ == "__main__":
    main()
