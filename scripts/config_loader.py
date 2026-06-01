"""Load and validate YAML config and GCN0 features JSON."""

import json
import logging
import re
import sys
from pathlib import Path

import yaml

PIPELINE_LOG = "pipeline.log"

# Default path relative to this file's location
_DEFAULT_GCN0_FEATURES = str(
    Path(__file__).parent.parent / "configs" / "gcn0_features.json"
)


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


def _normalize_method(label: str) -> str:
    """Normalize a computational method label for comparison.

    Strips non-alphanumeric characters and lowercases.
    "M062X/cc-pVDZ" and "m062x_cc-pvdz" both normalize to "m062xccpvdz".
    """
    return re.sub(r"[^a-z0-9]", "", label.lower())


def has_data(db: dict) -> bool:
    """Return True if this method has pre-computed data (identifiers file exists)."""
    return db.get("identifiers") is not None


def same_method_as_bank(db: dict, sb: dict) -> bool:
    """Return True if this method's computational method matches structure_bank's.

    Comparison is done after normalizing (lowercase, strip non-alphanumeric),
    so "M062X/cc-pVDZ" and "m062x_cc-pvdz" are considered equal.
    """
    if "method" not in db or "method" not in sb:
        return False
    return _normalize_method(db["method"]) == _normalize_method(sb["method"])


def needs_compute(db: dict, sb: dict | None = None) -> bool:
    """Return True if this method needs Gaussian computation for supplement.

    A method needs computation if it has a model_file AND its computational
    method differs from structure_bank's (otherwise bank data can be used directly).
    """
    if db.get("model_file") is None:
        return False
    if sb is not None and same_method_as_bank(db, sb):
        return False
    return True


def load_gcn0_features(path: str | None = None) -> dict:
    """Load GCN0 features from JSON. Defaults to configs/gcn0_features.json."""
    if path is None:
        path = _DEFAULT_GCN0_FEATURES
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
    for key in ("name", "structure_bank", "databases", "fitting", "supplement"):
        if key not in cfg:
            raise ValueError(f"Config missing required key: {key}")

    # --- structure_bank ---
    sb = cfg["structure_bank"]
    for field in ("method", "identifiers", "properties", "index_col", "inchi_col",
                   "target_col", "structure_root", "structure_pattern",
                   "charge", "gcn0_index"):
        if field not in sb:
            raise ValueError(f"structure_bank missing required field: {field}")

    # --- databases ---
    databases = cfg["databases"]
    if not isinstance(databases, dict):
        raise ValueError("databases must be a mapping, got: %s" % type(databases).__name__)
    has_any = False
    for db_key in ("method1", "method2"):
        db = databases.get(db_key, {})
        for field in ("name", "method", "index_col", "inchi_col", "target_col", "charge"):
            if field not in db:
                raise ValueError(f"databases.{db_key} missing required field: {field}")
        # identifiers/properties can be null (no pre-computed data)
        # model_file can be null (no computation needed)
        # Set defaults before needs_compute check
        db.setdefault("label", db["name"])
        db.setdefault("model_file", None)
        # structure_root/structure_pattern are required if has_data
        if db.get("identifiers") is not None:
            for field in ("structure_root", "structure_pattern"):
                if field not in db or db[field] is None:
                    raise ValueError(
                        f"databases.{db_key}.{field} required when identifiers is set")
        if has_data(db) or needs_compute(db, sb):
            has_any = True

    if not has_any:
        raise ValueError(
            "At least one method must have identifiers (pre-computed data) "
            "or model_file (needs computation)")

    # --- duplicate label check (labels are used for directory naming) ---
    label1 = databases["method1"]["label"]
    label2 = databases["method2"]["label"]
    if label1 == label2:
        msg = (
            "Duplicate method labels: method1.label=%r and method2.label=%r "
            "are identical. Each method must have a unique label to avoid "
            "directory naming conflicts. Please change one of the labels."
            % (label1, label2)
        )
        log = logging.getLogger("pipeline")
        if log.handlers:
            log.error(msg)
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        sys.exit(1)

    # --- fitting ---
    tc = cfg["fitting"].get("target_columns", {})
    for col in ("method1_target", "method2_target",
                "method1_index", "method2_index"):
        if col not in tc:
            raise ValueError(f"fitting.target_columns missing required field: {col}")
    if "thresholds" not in cfg["fitting"]:
        raise ValueError("fitting missing required key: thresholds")
    if not isinstance(cfg["fitting"]["thresholds"], list) or not cfg["fitting"]["thresholds"]:
        raise ValueError("fitting.thresholds must be a non-empty list")
    mode = cfg["fitting"].get("mode", "both")
    if mode not in ("correction", "prediction", "both"):
        raise ValueError(f"fitting.mode must be correction/prediction/both, got: {mode}")
    cfg["fitting"].setdefault("mode", "both")

    # --- supplement ---
    supp = cfg.get("supplement", {})
    for field in ("threshold", "min_count"):
        if field not in supp:
            raise ValueError(f"supplement missing required field: {field}")
    supp.setdefault("gcn0_per_type", None)

    # --- gcn0_features (optional, defaults to configs/gcn0_features.json) ---
    cfg.setdefault("gcn0_features", _DEFAULT_GCN0_FEATURES)


def _resolve_paths(cfg: dict, config_dir: Path):
    """Resolve relative paths against the config file's directory."""

    def resolve(path_str: str | None) -> str | None:
        if path_str is None:
            return None
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        return str((config_dir / p).resolve())

    # gcn0_features (CLI arg takes precedence, config as fallback)
    if "gcn0_features" in cfg:
        cfg["gcn0_features"] = resolve(cfg["gcn0_features"])

    # structure_bank
    sb = cfg["structure_bank"]
    sb["identifiers"] = resolve(sb["identifiers"])
    sb["properties"] = resolve(sb["properties"])
    sb["gcn0_index"] = resolve(sb["gcn0_index"])
    sb["structure_root"] = resolve(sb["structure_root"])

    # databases
    for db_key in ("method1", "method2"):
        db = cfg["databases"][db_key]
        db["identifiers"] = resolve(db.get("identifiers"))
        db["properties"] = resolve(db.get("properties"))
        if db.get("model_file"):
            db["model_file"] = resolve(db["model_file"])
        if db.get("structure_root"):
            db["structure_root"] = resolve(db["structure_root"])
