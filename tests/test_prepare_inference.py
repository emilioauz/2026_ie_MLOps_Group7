"""Tests for scripts/prepare_inference.py: the DVC stage that builds the new-campaigns file."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_inference.py"


def _load_script():
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("prepare_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load_script()

RULES = {"state_column": "state", "inference_states": ["live"], "leakage_columns": ["backers", "pledged"],
         "goal_column": "usd_goal_real", "min_goal": 10_000}


@pytest.fixture
def raw() -> pd.DataFrame:
    """Five raw campaigns: two live in scope, one live too small, two finished."""
    return pd.DataFrame({
        "ID": [1, 2, 3, 4, 5],
        "state": ["live", "successful", "live", "failed", "live"],
        "usd_goal_real": [20_000, 30_000, 5_000, 15_000, 10_000],
        "backers": [1, 2, 3, 4, 5],
        "name": list("abcde"),
    })


def test_unit_keeps_live_in_scope_rows_without_leakage(raw):
    new = prepare.select_new_campaigns(raw, **RULES)
    assert new["ID"].tolist() == [1, 5]
    assert list(new.columns) == ["ID", "usd_goal_real", "name"]
    assert new.index.tolist() == [0, 1]


def test_unit_no_min_goal_keeps_every_live_row(raw):
    new = prepare.select_new_campaigns(raw, **{**RULES, "min_goal": None})
    assert new["ID"].tolist() == [1, 3, 5]


def test_unit_raw_data_is_not_changed(raw):
    before = raw.copy()
    prepare.select_new_campaigns(raw, **RULES)
    pd.testing.assert_frame_equal(raw, before)


def test_unit_missing_column_raises(raw):
    with pytest.raises(ValueError, match="missing column"):
        prepare.select_new_campaigns(raw.drop(columns="state"), **RULES)


def test_unit_empty_states_raise(raw):
    with pytest.raises(ValueError, match="inference_states is empty"):
        prepare.select_new_campaigns(raw, **{**RULES, "inference_states": []})


def test_unit_no_selected_row_raises(raw):
    with pytest.raises(ValueError, match="nothing to score"):
        prepare.select_new_campaigns(raw, **{**RULES, "inference_states": ["suspended"]})


def test_integration_main_writes_file_the_pipeline_can_score(make_config, raw_campaigns):
    from src import clean_data, config, validate  # pylint: disable=import-outside-toplevel

    config_path, cfg = make_config()
    rows = raw_campaigns(n=40)
    rows.loc[:9, "state"] = "live"
    rows.to_csv(cfg["paths"]["raw_data"], index=False)
    output = prepare.main(["--config", str(config_path)])
    new = pd.read_csv(output)
    assert len(new) == 10 and "state" not in new.columns and "backers" not in new.columns
    clean = clean_data.clean_dataframe(new, None, **config.cleaning_rules(cfg, training=False))
    required, rules = config.validation_rules(cfg)
    assert validate.validate_dataframe(clean, required, None, **rules)
