"""Tests for src/config.py: reading config.yaml once and building the shared cleaning and validation rules."""

from pathlib import Path

import pytest
import yaml

from src import clean_data, config, validate


def _write(tmp_path: Path, cfg: dict) -> Path:
    """Write ``cfg`` as YAML and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


# ---------- unit: load_config ----------
def test_unit_load_config_returns_checked_dict(make_config):
    path, expected = make_config()
    assert config.load_config(path) == expected


def test_unit_load_config_missing_section_raises(make_config, tmp_path):
    _, cfg = make_config()
    del cfg["features"]
    with pytest.raises(KeyError, match="features"):
        config.load_config(_write(tmp_path, cfg))


def test_unit_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        config.load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    "evaluation, message",
    [
        ({"metric": ""}, "evaluation.metric"),
        ({"threshold": "high"}, "evaluation.threshold"),
        ({"threshold": True}, "evaluation.threshold"),
        ({"direction": "up"}, "evaluation.direction"),
        ({"shortlist_share": 0}, "shortlist_share must be in"),
        ({"shortlist_share": 1.5}, "shortlist_share must be in"),
        ({"shortlist_share": None}, "evaluation.shortlist_share"),
    ],
)
def test_unit_bad_evaluation_settings_raise(make_config, tmp_path, evaluation, message):
    _, cfg = make_config(evaluation=evaluation)
    with pytest.raises(ValueError, match=message):
        config.load_config(_write(tmp_path, cfg))


@pytest.mark.parametrize(
    "mlflow_cfg, message",
    [
        ({"enabled": True, "experiment_name": " "}, "mlflow.experiment_name"),
        ({"enabled": True, "registered_model_name": None}, "mlflow.registered_model_name"),
    ],
)
def test_unit_tracking_on_needs_names(make_config, tmp_path, mlflow_cfg, message):
    _, cfg = make_config(mlflow=mlflow_cfg)
    with pytest.raises(ValueError, match=message):
        config.load_config(_write(tmp_path, cfg))


def test_unit_tracking_section_must_be_mapping(make_config, tmp_path):
    _, cfg = make_config()
    cfg["mlflow"] = ["enabled"]
    with pytest.raises(ValueError, match="mlflow must be a mapping"):
        config.load_config(_write(tmp_path, cfg))


def test_unit_tracking_off_needs_no_names(make_config, tmp_path):
    _, cfg = make_config()
    cfg["mlflow"] = {"enabled": False}
    assert config.load_config(_write(tmp_path, cfg))["mlflow"] == {"enabled": False}


def test_unit_missing_optional_sections_are_fine(make_config, tmp_path):
    _, cfg = make_config()
    del cfg["mlflow"], cfg["api"]
    assert "mlflow" not in config.load_config(_write(tmp_path, cfg))


@pytest.mark.parametrize("batch_size", [0, -3, 2.5, True, "20"])
def test_unit_bad_api_batch_size_raises(make_config, tmp_path, batch_size):
    _, cfg = make_config(api={"log_batch_size": batch_size})
    with pytest.raises(ValueError, match="api.log_batch_size"):
        config.load_config(_write(tmp_path, cfg))


def test_unit_monitoring_exclude_must_be_a_list(make_config, tmp_path):
    _, cfg = make_config(api={"monitoring_exclude": "name"})
    with pytest.raises(ValueError, match="monitoring_exclude"):
        config.load_config(_write(tmp_path, cfg))


# ---------- unit: helpers ----------
def test_unit_resolve_path_joins_project_root(make_config, tmp_path):
    _, cfg = make_config(paths={"model": "models/model.joblib"})
    assert config.resolve_path(cfg, "model", tmp_path) == tmp_path / "models" / "model.joblib"


def test_unit_resolve_path_blank_entry_raises(make_config, tmp_path):
    _, cfg = make_config(paths={"model": "  "})
    with pytest.raises(ValueError, match="paths.model"):
        config.resolve_path(cfg, "model", tmp_path)


def test_unit_feature_columns_keep_order_and_drop_repeats(make_config):
    _, cfg = make_config(features={"numeric": ["a", "b"], "categorical": ["c", "a"]})
    assert config.feature_columns(cfg) == ["a", "b", "c"]


def test_unit_cleaning_rules_add_state_only_in_training(make_config):
    _, cfg = make_config()
    training = config.cleaning_rules(cfg, training=True)
    inference = config.cleaning_rules(cfg, training=False)
    assert training["state_column"] == "state" and training["training_states"] == {"successful": 1, "failed": 0}
    assert "state_column" not in inference and "training_states" not in inference
    assert "state_column" not in cfg["cleaning"]  # the config itself is never changed


def test_unit_validation_rules_split_required_from_rules(make_config):
    _, cfg = make_config()
    required, rules = config.validation_rules(cfg)
    assert required == cfg["validation"]["required_columns"]
    assert rules["id_column"] == "ID" and rules["forbidden_columns"] == ["backers"]
    assert "required_columns" not in rules and "required_columns" in cfg["validation"]


# ---------- integration: the rules drive clean_data and validate ----------
def test_integration_rules_clean_and_validate_raw_campaigns(make_config, raw_campaigns):
    _, cfg = make_config()
    clean = clean_data.clean_dataframe(raw_campaigns(), "success", **config.cleaning_rules(cfg, training=True))
    required, rules = config.validation_rules(cfg)
    assert validate.validate_dataframe(clean, required, "success", **rules)
    assert set(config.feature_columns(cfg)) <= set(clean.columns)
