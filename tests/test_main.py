"""Tests for src/main.py: split_data on its own, and main() running the whole stage-3 pipeline.

Every pipeline test writes ~120 synthetic campaigns in the raw Kickstarter layout plus a config
pointing every path into tmp_path (conftest.make_config), so it never touches the real CSV, the real
outputs or a real MLflow server. ``fake_mlflow`` switches tracking on against an in-memory server.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import infer, main as main_module, utils
from src.main import main, split_data


def _write_raw(cfg: dict, raw_campaigns, **kwargs) -> pd.DataFrame:
    """Write synthetic raw campaigns where the config expects the raw CSV."""
    raw = raw_campaigns(**kwargs)
    raw.to_csv(cfg["paths"]["raw_data"], index=False)
    return raw


def _read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- unit: split_data ----------
def test_unit_split_data_gives_60_20_20():
    X = pd.DataFrame({"x": range(100)})  # pylint: disable=invalid-name
    y = pd.Series([0, 1] * 50)
    X_train, X_val, X_test, y_train, _, _ = split_data(  # pylint: disable=invalid-name
        X, y, 0.2, 0.2, 42, True
    )
    assert (len(X_train), len(X_val), len(X_test)) == (60, 20, 20)
    assert y_train.mean() == 0.5


def test_unit_split_data_is_reproducible():
    X = pd.DataFrame({"x": range(50)})  # pylint: disable=invalid-name
    y = pd.Series([0, 1] * 25)
    first = split_data(X, y, 0.2, 0.2, 7, False)[0]
    second = split_data(X, y, 0.2, 0.2, 7, False)[0]
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("test_size, val_size", [(0, 0.2), (0.2, 1.0), (0.5, 0.5)])
def test_unit_split_data_bad_sizes_raise(test_size, val_size):
    with pytest.raises(ValueError, match="Bad split sizes"):
        split_data(
            pd.DataFrame({"x": range(10)}), pd.Series([0, 1] * 5), test_size, val_size, 0, False
        )


# ---------- integration: the whole pipeline, tracking off ----------
def test_integration_main_runs_pipeline_and_writes_outputs(make_config, raw_campaigns):
    path, cfg = make_config()
    _write_raw(cfg, raw_campaigns)
    main(path)
    paths = cfg["paths"]
    for key in ("clean_data", "model", "predictions", "metrics", "log_file"):
        assert Path(paths[key]).exists(), key
    report = _read_json(paths["metrics"])
    assert report["gate_met"] is True and report["gate"]["metric"] == "roc_auc"
    assert 0 < report["cutoff"] < 1 and "test" in report  # evaluate_on_test is on
    assert report["registered_version"] is None  # tracking off: nothing registered
    predictions = pd.read_csv(paths["predictions"])
    assert list(predictions.columns) == ["ID", "prediction", "probability"]


def test_integration_saved_model_carries_the_shortlist_cutoff(make_config, raw_campaigns):
    path, cfg = make_config()
    _write_raw(cfg, raw_campaigns)
    main(path)
    model = utils.load_model(Path(cfg["paths"]["model"]))
    assert infer.model_threshold(model, default=-1) == pytest.approx(_read_json(cfg["paths"]["metrics"])["cutoff"])


def test_integration_log_file_shows_the_gate(make_config, raw_campaigns):
    path, cfg = make_config()
    _write_raw(cfg, raw_campaigns)
    main(path)
    assert "Quality gate MET" in Path(cfg["paths"]["log_file"]).read_text(encoding="utf-8")


def test_integration_main_scores_inference_file_when_present(make_config, raw_campaigns):
    path, cfg = make_config()
    _write_raw(cfg, raw_campaigns)
    new = raw_campaigns(n=8, seed=1).drop(columns=["state", "backers"])
    new.to_csv(cfg["paths"]["inference_data"], index=False)
    main(path)
    assert len(pd.read_csv(cfg["paths"]["predictions"])) == 8


def test_integration_test_audit_can_be_switched_off(make_config, raw_campaigns):
    path, cfg = make_config(evaluation={"evaluate_on_test": False})
    _write_raw(cfg, raw_campaigns)
    main(path)
    assert "test" not in _read_json(cfg["paths"]["metrics"])


def test_integration_lower_is_better_gate_is_followed(make_config, raw_campaigns):
    path, cfg = make_config(evaluation={"direction": "lower_is_better", "threshold": 1.0})
    _write_raw(cfg, raw_campaigns)
    main(path)
    assert _read_json(cfg["paths"]["metrics"])["gate_met"] is True


# ---------- integration: the quality gate stops the run ----------
def test_integration_gate_not_met_exits_1_and_saves_no_model(make_config, raw_campaigns):
    path, cfg = make_config(evaluation={"threshold": 1.01})
    _write_raw(cfg, raw_campaigns)
    with pytest.raises(SystemExit) as stop:
        main(path)
    assert stop.value.code == 1
    assert not Path(cfg["paths"]["model"]).exists()
    assert not Path(cfg["paths"]["predictions"]).exists()
    report = _read_json(cfg["paths"]["metrics"])  # the reason stays on disk
    assert report["gate_met"] is False and report["gate"]["threshold"] == 1.01
    assert "Quality gate NOT MET" in Path(cfg["paths"]["log_file"]).read_text(encoding="utf-8")


def test_integration_main_exits_1_on_bad_data(make_config, raw_campaigns):
    path, cfg = make_config()
    raw_campaigns().drop(columns="main_category").to_csv(cfg["paths"]["raw_data"], index=False)
    with pytest.raises(SystemExit) as stop:
        main(path)
    assert stop.value.code == 1


def test_integration_main_exits_1_on_missing_config(tmp_path):
    with pytest.raises(SystemExit) as stop:
        main(tmp_path / "no_config.yaml")
    assert stop.value.code == 1


# ---------- integration: with MLflow tracking (in-memory server) ----------
def test_integration_tracking_registers_the_gated_model(make_config, raw_campaigns, fake_mlflow):
    path, cfg = make_config(mlflow={"enabled": True})
    _write_raw(cfg, raw_campaigns)
    main(path)
    (stored,) = fake_mlflow.runs.values()
    assert stored["status"] == "FINISHED"
    assert {"git_commit", "raw_data_md5"} <= set(stored["tags"])
    assert "val/roc_auc" in stored["metrics"] and "test/roc_auc" in stored["metrics"]
    assert ("model", "model.joblib") in stored["artifacts"]
    assert ("predictions", "predictions.csv") in stored["artifacts"]
    (version,) = fake_mlflow.registered["kickstarter_success_model"]
    assert version.tags["gate.met"] == "True"
    report = _read_json(cfg["paths"]["metrics"])
    assert report["registered_version"] == "kickstarter_success_model:v1"


def test_integration_failed_gate_registers_nothing(make_config, raw_campaigns, fake_mlflow):
    path, cfg = make_config(mlflow={"enabled": True}, evaluation={"threshold": 1.01})
    _write_raw(cfg, raw_campaigns)
    with pytest.raises(SystemExit):
        main(path)
    (stored,) = fake_mlflow.runs.values()
    assert stored["status"] == "FAILED" and stored["metrics"]["gate/gate_met"] == 0.0
    assert not fake_mlflow.registered  # no model version exists for a model that missed the gate


def test_unit_project_root_is_the_repository():
    assert (main_module.PROJECT_ROOT / "config.yaml").exists()
