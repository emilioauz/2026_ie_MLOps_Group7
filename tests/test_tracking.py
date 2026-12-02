"""Tests for src/tracking.py, fully offline: MLflow is replaced by FakeMlflowClient (tests/conftest.py)."""

import logging
import subprocess

import numpy as np
import pandas as pd
import pytest

from src import tracking


@pytest.fixture
def tracked_cfg(make_config):
    """A config with tracking switched on (the server comes from the fake_mlflow fixture)."""
    _, cfg = make_config(mlflow={"enabled": True, "run_name": "01-rf", "tags": {"stage": "baseline"},
                                 "notes": "baseline run"})
    return cfg


def _only_run(client):
    """The single run the fake server holds."""
    assert len(client.runs) == 1
    return next(iter(client.runs.values()))


# ---------- unit: switches and settings ----------
def test_unit_setting_reads_mlflow_section(make_config):
    _, cfg = make_config(mlflow={"experiment_name": "e"})
    assert tracking.setting(cfg, "experiment_name") == "e"
    assert tracking.setting({}, "experiment_name", "default") == "default"
    assert tracking.setting({"mlflow": "broken"}, "experiment_name") is None


def test_unit_tracking_enabled_needs_config_and_server(tracked_cfg, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
    assert tracking.tracking_enabled(tracked_cfg)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "  ")
    assert not tracking.tracking_enabled(tracked_cfg)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
    assert not tracking.tracking_enabled({"mlflow": {"enabled": False}})


def test_unit_flatten_nests_keys_and_cuts_long_values():
    flat = tracking.flatten({"a": {"b": 1, "c": [1, 2]}, "d": "x" * 600})
    assert flat == {"a.b": "1", "a.c": "[1, 2]", "d": "x" * tracking.MAX_PARAM_LENGTH}


# ---------- unit: lineage ----------
def test_unit_git_commit_reads_the_checkout(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "x"], cwd=tmp_path, check=True)
    assert len(tracking.git_commit(tmp_path)) == 40


def test_unit_git_commit_falls_back_without_git(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(tracking.subprocess, "run", no_git)
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    assert tracking.git_commit(tmp_path) == "abc123"
    monkeypatch.delenv("GITHUB_SHA")
    assert tracking.git_commit(tmp_path) == "unknown"


def test_unit_dvc_pointer_md5_reads_pointer(tmp_path):
    data = tmp_path / "raw.csv"
    (tmp_path / "raw.csv.dvc").write_text("outs:\n- md5: 1234abcd\n  path: raw.csv\n", encoding="utf-8")
    assert tracking.dvc_pointer_md5(data) == "1234abcd"


@pytest.mark.parametrize("content", [None, "outs: []\n", "{{not yaml", "just text\n"])
def test_unit_dvc_pointer_md5_unknown_when_unreadable(tmp_path, content):
    if content is not None:
        (tmp_path / "raw.csv.dvc").write_text(content, encoding="utf-8")
    assert tracking.dvc_pointer_md5(tmp_path / "raw.csv") == "unknown"


def test_unit_run_lineage_without_raw_path(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "git_commit", lambda root: "sha")
    assert tracking.run_lineage({"paths": {}}, tmp_path) == {"git_commit": "sha", "raw_data_md5": "unknown"}


# ---------- unit: run lifecycle ----------
def test_unit_start_run_off_returns_none(make_config, fake_mlflow, tmp_path, monkeypatch):
    _, cfg = make_config()  # mlflow.enabled is false in the test config
    assert tracking.start_run(cfg, tmp_path) is None
    _, cfg = make_config(mlflow={"enabled": True})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")  # no server named
    assert tracking.start_run(cfg, tmp_path) is None
    assert not fake_mlflow.runs


def test_unit_start_run_stores_params_and_lineage_tags(tracked_cfg, fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "git_commit", lambda root: "sha")
    run = tracking.start_run(tracked_cfg, tmp_path)
    stored = _only_run(fake_mlflow)
    assert run.name == "01-rf" and stored["name"] == "01-rf"
    assert fake_mlflow.experiments == {"kickstarter-test": "0"}
    assert stored["tags"]["git_commit"] == "sha" and stored["tags"]["raw_data_md5"] == "unknown"
    assert stored["tags"]["stage"] == "baseline" and stored["tags"]["job_type"] == "training-pipeline"
    assert stored["tags"]["mlflow.note.content"] == "baseline run"
    assert stored["params"]["evaluation.threshold"] == "0.7"
    assert stored["params"]["model.type"] == "random_forest"


def test_unit_start_run_reuses_existing_experiment(tracked_cfg, fake_mlflow, tmp_path):
    fake_mlflow.create_experiment("kickstarter-test")
    tracking.start_run(tracked_cfg, tmp_path)
    assert len(fake_mlflow.experiments) == 1


def test_unit_unreachable_server_continues_untracked(tracked_cfg, fake_mlflow, tmp_path, monkeypatch, caplog):
    def offline(name):
        raise ConnectionError("DagsHub is down")

    monkeypatch.setattr(fake_mlflow, "get_experiment_by_name", offline)
    with caplog.at_level(logging.WARNING):
        assert tracking.start_run(tracked_cfg, tmp_path) is None
    assert "DagsHub is down" in caplog.text


def test_unit_none_run_makes_every_logger_a_no_op(tmp_path):
    tracking.log_metrics(None, {"a": 1})
    tracking.log_table(None, "t", pd.DataFrame({"a": [1]}))
    tracking.log_validation_plots(None, pd.Series([0, 1]), np.array([[0.5, 0.5]] * 2))
    assert tracking.log_file_artifact(None, name="m", artifact_type="model", file_path=tmp_path,
                                      description="d") is None
    tracking.finish_run(None)


def test_unit_log_metrics_prefixes_keys(tracked_cfg, fake_mlflow, tmp_path):
    run = tracking.start_run(tracked_cfg, tmp_path)
    tracking.log_metrics(run, {"roc_auc": np.float64(0.7)}, prefix="val/")
    assert _only_run(fake_mlflow)["metrics"] == {"val/roc_auc": 0.7}


def test_unit_log_table_skips_empty_frames(tracked_cfg, fake_mlflow, tmp_path):
    run = tracking.start_run(tracked_cfg, tmp_path)
    tracking.log_table(run, "t", pd.DataFrame())
    tracking.log_table(run, "t", pd.DataFrame({"a": [1, 2]}))
    assert _only_run(fake_mlflow)["tables"] == {"t.json": 2}


@pytest.mark.parametrize("class_names", [["failed", "successful"], None])
def test_unit_log_validation_plots_logs_two_curves(tracked_cfg, fake_mlflow, tmp_path, class_names):
    run = tracking.start_run(tracked_cfg, tmp_path)
    tracking.log_validation_plots(run, pd.Series([0, 1, 0, 1]),
                                  np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]]), class_names)
    assert _only_run(fake_mlflow)["figures"] == ["plots/roc_curve_val.png", "plots/pr_curve_val.png"]


def test_unit_non_model_file_is_logged_but_not_registered(tracked_cfg, fake_mlflow, tmp_path):
    run = tracking.start_run(tracked_cfg, tmp_path)
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("ID,prediction\n1,0\n", encoding="utf-8")
    assert tracking.log_file_artifact(run, name="m-predictions", artifact_type="predictions",
                                      file_path=predictions, description="scores") is None
    stored = _only_run(fake_mlflow)
    assert stored["artifacts"] == [("predictions", "predictions.csv")] and not stored["dicts"]
    assert not fake_mlflow.registered


def test_unit_model_file_is_registered_with_metadata_tags(tracked_cfg, fake_mlflow, tmp_path):
    run = tracking.start_run(tracked_cfg, tmp_path)
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"x")
    concrete = tracking.log_file_artifact(run, name="kickstarter_success_model", artifact_type="model",
                                          file_path=model_file, description="gated",
                                          metadata={"shortlist_cutoff": 0.4, "lineage": {"git_commit": "sha"}})
    assert concrete == "kickstarter_success_model:v1"
    stored = _only_run(fake_mlflow)
    assert stored["artifacts"] == [("model", "model.joblib")]
    assert stored["dicts"]["model/kickstarter_success_model_metadata.json"]["shortlist_cutoff"] == 0.4
    version = fake_mlflow.registered["kickstarter_success_model"][0]
    assert version.source == f"runs:/{run.run_id}/model" and version.run_id == run.run_id
    assert version.tags == {"shortlist_cutoff": "0.4", "lineage.git_commit": "sha"}
    assert version.description == "gated"


def test_unit_second_model_becomes_version_two(tracked_cfg, fake_mlflow, tmp_path):
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"x")
    for expected in ("kickstarter_success_model:v1", "kickstarter_success_model:v2"):
        run = tracking.start_run(tracked_cfg, tmp_path)
        assert tracking.log_file_artifact(run, name="kickstarter_success_model", artifact_type="model",
                                          file_path=model_file, description="gated") == expected


def test_unit_finish_run_sets_status(tracked_cfg, fake_mlflow, tmp_path):
    run = tracking.start_run(tracked_cfg, tmp_path)
    tracking.finish_run(run, exit_code=1)
    assert _only_run(fake_mlflow)["status"] == "FAILED"
    tracking.finish_run(run)
    assert _only_run(fake_mlflow)["status"] == "FINISHED"


# ---------- unit: monitoring batches ----------
ROWS = [{"ID": 1, "prediction": 1, "probability": 0.8}, {"ID": 2, "prediction": 0, "probability": 0.2}]


def test_unit_prediction_batch_logs_table_and_monitoring_numbers(tracked_cfg, fake_mlflow):
    tracking.log_prediction_batch(tracked_cfg, ROWS)
    run = _only_run(fake_mlflow)
    assert run["tags"] == {"job_type": "inference-batch"}
    assert run["tables"] == {"inference_logs.json": 2}
    assert run["metrics"]["monitoring/batch_size"] == 2
    assert run["metrics"]["monitoring/flagged_share"] == pytest.approx(0.5)
    assert run["metrics"]["monitoring/mean_probability"] == pytest.approx(0.5)
    assert run["status"] == "FINISHED"


def test_unit_prediction_batch_skipped_when_off_or_empty(make_config, tracked_cfg, fake_mlflow):
    _, off_cfg = make_config()
    tracking.log_prediction_batch(off_cfg, ROWS)
    tracking.log_prediction_batch(tracked_cfg, [])
    assert not fake_mlflow.runs


def test_unit_prediction_batch_never_raises(tracked_cfg, fake_mlflow, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise ConnectionError("MLflow is down")

    monkeypatch.setattr(fake_mlflow, "create_run", broken)
    with caplog.at_level(logging.ERROR):
        tracking.log_prediction_batch(tracked_cfg, ROWS)
    assert "MLflow is down" in caplog.text


def test_unit_default_client_points_at_tracking_uri(monkeypatch):
    seen = {}
    monkeypatch.setenv("MLFLOW_TRACKING_URI", " https://dagshub.com/o/r.mlflow ")
    monkeypatch.setattr(tracking.mlflow, "MlflowClient", lambda tracking_uri: seen.setdefault("uri", tracking_uri))
    tracking._client()  # pylint: disable=protected-access
    assert seen["uri"] == "https://dagshub.com/o/r.mlflow"


# ---------- integration: a full training run against the fake server ----------
def test_integration_run_lifecycle_records_everything(tracked_cfg, fake_mlflow, tmp_path):
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"x")
    run = tracking.start_run(tracked_cfg, tmp_path)
    tracking.log_metrics(run, {"roc_auc": 0.74}, prefix="val/")
    tracking.log_file_artifact(run, name="kickstarter_success_model", artifact_type="model",
                               file_path=model_file, description="gated")
    tracking.finish_run(run)
    stored = _only_run(fake_mlflow)
    assert stored["metrics"]["val/roc_auc"] == pytest.approx(0.74)
    assert [v.version for v in fake_mlflow.registered["kickstarter_success_model"]] == ["1"]
    assert stored["status"] == "FINISHED"
