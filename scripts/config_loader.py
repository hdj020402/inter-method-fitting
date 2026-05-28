"""Load and validate YAML config and GCN0 features JSON."""

import json
import logging
import os
import sys
import time
from pathlib import Path

import yaml

PIPELINE_LOG = "pipeline.log"


def init_logging() -> logging.Logger:
    """Configure logging to stderr (real-time) and pipeline.log (append).

    Log levels can be set via the ``logging`` section in the YAML config.
    Call ``apply_logging_config(cfg)`` after loading the config to adjust levels.
    """
    log = logging.getLogger("pipeline")
    log.setLevel(logging.DEBUG)
    if log.handlers:
        return log

    fmt = logging.Formatter("%(asctime)s [%(levelname)-5s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(PIPELINE_LOG, mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    log.addHandler(sh)

    return log


def apply_logging_config(cfg: dict):
    """Apply log level overrides from the YAML ``logging`` section.

    Example YAML::

        logging:
          file: DEBUG
          console: WARNING
    """
    lc = cfg.get("logging", {})
    log = logging.getLogger("pipeline")
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    for handler in log.handlers:
        if isinstance(handler, logging.FileHandler):
            key = "file"
        elif isinstance(handler, logging.StreamHandler):
            key = "console"
        else:
            continue
        if key in lc and lc[key] in level_map:
            handler.setLevel(level_map[lc[key]])


def log_header(log: logging.Logger, step: str, config_path: str):
    """Write a clearly delimited header into the log."""
    line = "=" * 66
    log.info(line)
    log.info("Step %s  %s  --config %s", step, sys.argv[0], config_path)
    log.info(line)


def load_gcn0_features(path: str | None = None) -> dict:
    """Load GCN0 features from JSON. Defaults to configs/gcn0_features.json."""
    if path is None:
        path = Path(__file__).parent.parent / "configs" / "gcn0_features.json"
    with open(path) as f:
        data = json.load(f)
    for key in ("atoms", "gcn0", "singletons"):
        if key not in data:
            raise ValueError(f"gcn0_features.json missing required key: {key}")
    return data


def load_config(path: str) -> dict:
    """Load and validate a method-pair YAML config.

    All relative paths in the config are resolved against the config file's
    parent directory. Returns a dict with resolved paths.
    """
    config_path = Path(path).resolve()
    config_dir = config_path.parent

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    _validate(cfg)
    _resolve_paths(cfg, config_dir)
    return cfg


def _validate(cfg: dict):
    for key in ("name", "databases", "fitting", "supplement"):
        if key not in cfg:
            raise ValueError(f"Config missing required key: {key}")

    for db_key in ("method1", "method2"):
        db = cfg["databases"].get(db_key, {})
        for field in ("name", "identifiers", "properties", "index_col",
                       "inchi_col", "target_col", "structure_root",
                       "structure_pattern", "charge"):
            if field not in db:
                raise ValueError(f"databases.{db_key} missing required field: {field}")

    tc = cfg["fitting"].get("target_columns", {})
    for col in ("method1_target", "method2_target",
                "method1_index", "method2_index"):
        if col not in tc:
            raise ValueError(f"fitting.target_columns missing required field: {col}")
    if "thresholds" not in cfg["fitting"]:
        raise ValueError("fitting missing required key: thresholds")

    supp = cfg.get("supplement", {})
    for field in ("source_db", "gcn0_index", "threshold", "min_count"):
        if field not in supp:
            raise ValueError(f"supplement missing required field: {field}")
    if supp["source_db"] not in ("method1", "method2"):
        raise ValueError(f"supplement.source_db must be 'method1' or 'method2'")


def _resolve_paths(cfg: dict, config_dir: Path):
    """Resolve relative paths against the config file's directory."""
    def resolve(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        return str((config_dir / p).resolve())

    for db_key in ("method1", "method2"):
        db = cfg["databases"][db_key]
        db["identifiers"] = resolve(db["identifiers"])
        db["properties"] = resolve(db["properties"])
        db["structure_root"] = str(Path(db["structure_root"]))

    supp = cfg["supplement"]
    supp["gcn0_index"] = resolve(supp["gcn0_index"])
    if "model_file" in supp and supp["model_file"]:
        supp["model_file"] = resolve(supp["model_file"])
