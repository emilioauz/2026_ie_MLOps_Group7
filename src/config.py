"""
config.py  [Shared settings: read and check config.yaml once]
=============================================================
Purpose   One place that reads config.yaml and builds the values the pipeline and the API need
Input     Path to config.yaml
Output    The configuration as a dictionary, checked before any heavy work starts
Called by main.py (training pipeline), api.py (live predictions), scripts/prepare_inference.py

Why it matters
- Training (main.py) and serving (api.py) must clean and validate data with the SAME rules.
  Both build their rules here, so a live request is treated exactly like a training row
  (no training-serving skew)
- The API never imports main.py: the serving image ships without the training code
- A typo in config.yaml stops the run in the first second, with a message naming the key to fix

Tests     tests/test_config.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src import utils

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS = (
    "paths",
    "logging",
    "data",
    "cleaning",
    "validation",
    "features",
    "split",
    "model",
    "evaluation",
)
GATE_DIRECTIONS = ("higher_is_better", "lower_is_better")


def _require_number(section: dict, key: str, where: str) -> float:
    """Return ``section[key]`` as a float, or raise a ValueError naming ``where.key``."""
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config.yaml: {where}.{key} must be a number, got {value!r}")
    return float(value)


def _require_text(section: dict, key: str, where: str) -> str:
    """Return ``section[key]`` as a stripped string, or raise a ValueError naming ``where.key``."""
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config.yaml: {where}.{key} must be a non-empty string, got {value!r}")
    return value.strip()


def _check_evaluation(cfg: dict) -> None:
    """Check the quality gate and the shortlist capacity: the two numbers the case rests on."""
    evaluation = cfg["evaluation"]
    _require_text(evaluation, "metric", "evaluation")
    _require_number(evaluation, "threshold", "evaluation")
    if evaluation.get("direction") not in GATE_DIRECTIONS:
        raise ValueError(
            f"config.yaml: evaluation.direction must be one of {list(GATE_DIRECTIONS)}, "
            f"got {evaluation.get('direction')!r}"
        )
    share = _require_number(evaluation, "shortlist_share", "evaluation")
    if not 0 < share <= 1:
        raise ValueError(f"config.yaml: evaluation.shortlist_share must be in (0, 1], got {share}")


def _check_tracking(cfg: dict) -> None:
    """When MLflow tracking is on, the experiment and the registered model's name must be set.

    Tracking runs on MLflow hosted by DagsHub (new W&B accounts can no longer be created).
    The server address and credentials are secrets: they come from the environment
    (MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD), never from config.yaml.
    """
    mlflow_cfg = cfg.get("mlflow") or {}
    if not isinstance(mlflow_cfg, dict):
        raise ValueError("config.yaml: mlflow must be a mapping of settings")
    if mlflow_cfg.get("enabled", False):
        _require_text(mlflow_cfg, "experiment_name", "mlflow")
        _require_text(mlflow_cfg, "registered_model_name", "mlflow")


def _check_api(cfg: dict) -> None:
    """The monitoring batch size is a whole number >= 1; the excluded fields are a list."""
    api_cfg = cfg.get("api") or {}
    batch_size = api_cfg.get("log_batch_size", 1)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(
            f"config.yaml: api.log_batch_size must be an integer >= 1, got {batch_size!r}"
        )
    if not isinstance(api_cfg.get("monitoring_exclude", []), list):
        raise ValueError("config.yaml: api.monitoring_exclude must be a list of field names")


def load_config(config_path: Path) -> dict:
    """Read config.yaml and check it before any data is loaded.

    Args:
        config_path: Location of config.yaml.

    Returns:
        The configuration as a nested dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a required top-level section is missing.
        ValueError: If the YAML is invalid, or a gate, tracking or API setting is unusable.

    Why: main.py and api.py both start here, so a broken setting fails the same way everywhere.
    """
    cfg = utils.load_config(config_path, REQUIRED_SECTIONS)
    _check_evaluation(cfg)
    _check_tracking(cfg)
    _check_api(cfg)
    return cfg


def resolve_path(cfg: dict, key: str, project_root: Path) -> Path:
    """Turn ``paths.<key>`` into an absolute path.

    Args:
        cfg: Configuration from load_config.
        key: Name of the entry under ``paths``, e.g. ``"model"``.
        project_root: Repository root; relative paths are read from here.

    Returns:
        ``project_root / paths.<key>`` (an absolute entry is kept as it is).

    Raises:
        ValueError: If ``paths.<key>`` is missing or blank.

    Why: the pipeline behaves the same whichever folder it is started from.
    """
    return Path(project_root) / _require_text(cfg["paths"], key, "paths")


def feature_columns(cfg: dict) -> list[str]:
    """Return the model's input columns, numeric first, each once.

    Args:
        cfg: Configuration from load_config.

    Returns:
        ``features.numeric`` followed by ``features.categorical``.

    Why: training, batch inference and the API must give the model the same columns, same order.
    """
    features = cfg["features"]
    return list(dict.fromkeys(list(features["numeric"]) + list(features["categorical"])))


def cleaning_rules(cfg: dict, training: bool) -> dict[str, Any]:
    """Build the keyword arguments for ``clean_data.clean_dataframe``.

    Args:
        cfg: Configuration from load_config.
        training: True adds the state column and its 0/1 mapping (training mode only).

    Returns:
        The ``cleaning`` section, plus ``state_column`` and ``training_states`` in training mode.

    Why: the API calls this with training=False, so live requests are cleaned like training rows.
    """
    rules = dict(cfg["cleaning"])
    if training:
        rules["state_column"] = cfg["data"]["state_column"]
        rules["training_states"] = cfg["data"]["training_states"]
    return rules


def validation_rules(cfg: dict) -> tuple[list[str], dict[str, Any]]:
    """Build the arguments for ``validate.validate_dataframe``.

    Args:
        cfg: Configuration from load_config.

    Returns:
        ``(required_columns, keyword_rules)``: the columns that must be present, and every
        other rule (ranges, unique ID, positive columns, forbidden leakage columns).

    Why: one source for the data contract, shared by training, batch inference and the API.
    """
    rules = dict(cfg["validation"])
    required = list(rules.pop("required_columns"))
    rules["id_column"] = cfg["data"]["id_column"]
    rules["forbidden_columns"] = cfg["cleaning"]["leakage_columns"]
    return required, rules
