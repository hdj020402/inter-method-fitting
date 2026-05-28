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


def _label(db: dict) -> str:
    return db.get("label", db["name"])


def fitting(cfg, feat, direction: str, feature_path: str, target_db: pd.DataFrame,
            run_tag: str):
    """Run OLS fitting for one direction. run_tag is "init" or "merged"."""
    tc = cfg["fitting"]["target_columns"]
    atom_list = feat["atoms"]
    gcn0_list = feat["gcn0"]

    if direction == "method1_to_method2":
        pred_col = tc["method1_target"]
        target_col = tc["method2_target"]
        pair_dir = f"{_label(cfg['databases']['method1'])}_to_{_label(cfg['databases']['method2'])}"
    else:
        pred_col = tc["method2_target"]
        target_col = tc["method1_target"]
        pair_dir = f"{_label(cfg['databases']['method2'])}_to_{_label(cfg['databases']['method1'])}"

    for thr in cfg["fitting"]["thresholds"]:
        thr_tag = f"rmsd_lt_{thr}".replace(".", "p")
        index_filter = target_db.index[target_db["rmsd"] < thr].tolist()

        for method_name, feature_cols in [
            ("atom", atom_list),
            ("atom_gcn0", atom_list + gcn0_list),
        ]:
            out_dir = Path(pair_dir) / run_tag / method_name / thr_tag
            out_dir.mkdir(parents=True, exist_ok=True)

            ds = ParquetDataset(
                feature_path,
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
                "  %s/%s/%s/%s  n=%s  MAE=%.6f  RMSE=%.6f  R2=%.6f",
                pair_dir, run_tag, method_name, thr_tag, n,
                metrics["MAE"], metrics["RMSE"], metrics["R2"])


def main():
    setup_logging("WARNING")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--direction", choices=["method1_to_method2", "method2_to_method1", "both"],
                        default="both")
    parser.add_argument("--feature", default="feature.parquet")
    parser.add_argument("--target", default="target.parquet")
    parser.add_argument("--gcn0-features", default=None)
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "3/10", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features(args.gcn0_features)

    stem = Path(args.feature).stem
    run_tag = "init" if stem == "feature" else stem[len("feature_"):]
    log.info("Feature: %s  Target: %s  Run tag: %s", args.feature, args.target, run_tag)

    target_db = pd.read_parquet(args.target)

    if args.direction in ("method1_to_method2", "both"):
        fitting(cfg, feat, "method1_to_method2", args.feature, target_db, run_tag)
    if args.direction in ("method2_to_method1", "both"):
        fitting(cfg, feat, "method2_to_method1", args.feature, target_db, run_tag)


if __name__ == "__main__":
    main()
