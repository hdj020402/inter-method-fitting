"""
Train OLS linear regression models across RMSD thresholds and feature sets.

Supports two modes:
  - correction: E_target = beta * E_source + sum(gamma_i * feature_i)
  - prediction: E_target = sum(gamma_i * feature_i)  (no source energy)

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
            run_tag: str, mode: str):
    """Run OLS fitting for one direction.

    Args:
        mode: "correction" or "prediction"
    """
    tc = cfg["fitting"]["target_columns"]
    atom_list = feat["atoms"]
    gcn0_list = feat["gcn0"]

    if direction == "method1_to_method2":
        pred_col = tc["method1_target"]
        target_col = tc["method2_target"]
        m1_label = _label(cfg['databases']['method1'])
        m2_label = _label(cfg['databases']['method2'])
        pair_dir = f"{m1_label}_to_{m2_label}"
    else:
        pred_col = tc["method2_target"]
        target_col = tc["method1_target"]
        m1_label = _label(cfg['databases']['method1'])
        m2_label = _label(cfg['databases']['method2'])
        pair_dir = f"{m2_label}_to_{m1_label}"

    for thr in cfg["fitting"]["thresholds"]:
        thr_tag = f"rmsd_lt_{thr}".replace(".", "p")
        index_filter = target_db.index[target_db["rmsd"] < thr].tolist()

        for method_name, feature_cols in [
            ("atom", atom_list),
            ("atom_gcn0", atom_list + gcn0_list),
        ]:
            out_dir = Path(mode) / pair_dir / run_tag / method_name / thr_tag
            out_dir.mkdir(parents=True, exist_ok=True)

            if mode == "correction":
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
            else:  # prediction
                ds = ParquetDataset(
                    feature_path,
                    feature_columns=feature_cols,
                    external_columns={
                        "target": np.array(target_db[target_col]),
                    },
                    target_column="target",
                    index_filter=index_filter,
                )

            model = MLR(method="ols")
            model.fit(ds)
            metrics = model.evaluate(ds, metrics=["MAE", "R2", "RMSE"])
            model.save(str(out_dir / "fitting.json"), extra_info=metrics)
            model.save_predictions(ds, str(out_dir / "prediction.parquet"))
            n = len(index_filter)
            logging.getLogger("pipeline").info(
                "  %s/%s/%s/%s/%s  n=%d  MAE=%.6f  RMSE=%.6f  R2=%.6f",
                mode, pair_dir, run_tag, method_name, thr_tag, n,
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
    parser.add_argument("--mode", choices=["correction", "prediction", "both"],
                        default=None,
                        help="Override config fitting.mode")
    args = parser.parse_args()

    log = init_logging()
    log_header(log, "3/11", args.config)

    cfg = load_config(args.config)
    apply_logging_config(cfg)
    feat = load_gcn0_features(args.gcn0_features or cfg.get("gcn0_features"))

    mode = args.mode or cfg["fitting"]["mode"]
    modes = ["correction", "prediction"] if mode == "both" else [mode]

    stem = Path(args.feature).stem
    run_tag = "init" if stem == "feature" else stem[len("feature_"):]
    log.info("Feature: %s  Target: %s  Run tag: %s  Mode: %s",
             args.feature, args.target, run_tag, mode)

    target_db = pd.read_parquet(args.target)

    for m in modes:
        if args.direction in ("method1_to_method2", "both"):
            fitting(cfg, feat, "method1_to_method2", args.feature, target_db, run_tag, m)
        if args.direction in ("method2_to_method1", "both"):
            fitting(cfg, feat, "method2_to_method1", args.feature, target_db, run_tag, m)


if __name__ == "__main__":
    main()
