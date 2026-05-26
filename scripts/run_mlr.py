"""
Train OLS linear regression models across RMSD thresholds and feature sets.

Usage:
    cd fitting/<method_pair>/
    python ../../scripts/run_mlr.py --config ../../configs/<pair>.yaml [--direction both]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from mlr import ParquetDataset, MLR, setup_logging
from config_loader import apply_logging_config, init_logging, log_header, load_config, load_gcn0_features


def fitting(cfg, feat, direction: str, target_db: pd.DataFrame):
    """Run OLS fitting for one direction."""
    tc = cfg["fitting"]["target_columns"]
    atom_list = feat["atoms"]
    gcn0_list = feat["gcn0"]

    if direction == "method1_to_method2":
        pred_col = tc["method1_target"]
        target_col = tc["method2_target"]
        out_dir_name = f"{cfg['databases']['method1']['name']}_to_{cfg['databases']['method2']['name']}"
    else:
        pred_col = tc["method2_target"]
        target_col = tc["method1_target"]
        out_dir_name = f"{cfg['databases']['method2']['name']}_to_{cfg['databases']['method1']['name']}"

    for thr in cfg["fitting"]["thresholds"]:
        tag = f"rmsd_lt_{thr}".replace(".", "p")
        index_filter = target_db.index[target_db["rmsd"] < thr].tolist()

        for method_name, feature_cols in [
            ("atom", atom_list),
            ("atom_gcn0", atom_list + gcn0_list),
        ]:
            out_dir = Path(out_dir_name) / method_name / tag
            out_dir.mkdir(parents=True, exist_ok=True)

            ds = ParquetDataset(
                "feature.parquet",
                feature_columns=["pred"] + feature_cols,
                external_columns={
                    "pred": np.array(target_db[pred_col]),
                    "target": np.array(target_db[target_col]),
                },
                target_column="target",
                index_filter=index_filter,
            )
            model = MLR(method="ols")
            metrics = model.fit(ds, metrics=["MAE", "R2", "RMSE"])
            model.save(str(out_dir / "fitting.json"), extra_info=metrics)
            model.save_predictions(ds, str(out_dir / "prediction.parquet"))
            n = metrics.get("n_samples", "?")
            logging.getLogger("pipeline").info(
                "  %s/%s/%s  n=%s  MAE=%.6f  RMSE=%.6f  R2=%.6f",
                out_dir_name, method_name, tag, n,
                metrics["MAE"], metrics["RMSE"], metrics["R2"])


def main():
    setup_logging("WARNING")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--direction", choices=["method1_to_method2", "method2_to_method1", "both"],
                        default="both")
    parser.add_argument("--gcn0-features", default=None)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "3/10", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features(args.gcn0_features)

    target_db = pd.read_parquet("target.parquet")

    if args.direction in ("method1_to_method2", "both"):
        fitting(cfg, feat, "method1_to_method2", target_db)
    if args.direction in ("method2_to_method1", "both"):
        fitting(cfg, feat, "method2_to_method1", target_db)


if __name__ == "__main__":
    main()
