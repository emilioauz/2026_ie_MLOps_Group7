"""Tests for src/api.py: the live API, offline, against a small model trained by the real pipeline."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from src import api, infer, main as pipeline, utils
from tests.conftest import build_config, build_raw_campaigns

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "scripts" / "sample_request.json")
                    .read_text(encoding="utf-8"))


def _campaigns(n: int = 6, seed: int = 3) -> list[dict]:
    """New campaigns in the API's request layout (raw columns known at launch)."""
    rows = build_raw_campaigns(n=n, seed=seed).drop(columns=["state", "backers"])
    rows["launched"] = pd.to_datetime(rows["launched"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    rows["ID"] = rows["ID"] + 500_000
    return rows.to_dict(orient="records")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Run the real pipeline once on synthetic data; returns (config path, config, new campaigns)."""
    tmp = tmp_path_factory.mktemp("api")
    cfg = build_config(tmp)
    build_raw_campaigns().to_csv(cfg["paths"]["raw_data"], index=False)
    new = _campaigns()
    pd.DataFrame(new).to_csv(cfg["paths"]["inference_data"], index=False)
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WANDB_MODE", "disabled")
        pipeline.main(path)
    return path, cfg, new


@pytest.fixture
def client(trained, monkeypatch):
    """A TestClient whose startup loads the trained model; the monitoring buffer starts empty."""
    monkeypatch.setattr(api, "CONFIG_PATH", trained[0])
    api.LOG_BUFFER.clear()
    with TestClient(api.app) as test_client:
        yield test_client
    api.LOG_BUFFER.clear()


@pytest.fixture
def sent_batches(monkeypatch):
    """Record every monitoring batch instead of sending it to W&B."""
    batches = []
    monkeypatch.setattr(api.tracking, "log_prediction_batch", lambda cfg, rows: batches.append(rows))
    return batches


# ---------- unit: endpoints ----------
def test_unit_root_points_to_docs(client):
    assert "/docs" in client.get("/").json()["message"]


def test_unit_health_reports_version_and_commit(client, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "local", "git_commit": "abc1234"}


def test_unit_model_version_comes_from_the_image(trained, monkeypatch):
    monkeypatch.setattr(api, "CONFIG_PATH", trained[0])
    monkeypatch.setenv("MODEL_VERSION", "kickstarter_success_model:v9")
    with TestClient(api.app) as test_client:
        assert test_client.get("/health").json()["model_version"] == "kickstarter_success_model:v9"


def test_unit_predict_sample_request(client):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert [item["ID"] for item in body["predictions"]] == [r["ID"] for r in SAMPLE["records"]]
    for item in body["predictions"]:
        assert 0 <= item["probability"] <= 1
        assert item["shortlisted"] == (item["probability"] >= body["shortlist_cutoff"])
    assert response.headers["X-Correlation-ID"]


def test_unit_cutoff_is_the_one_stored_in_the_model(client, trained):
    model = utils.load_model(trained[1]["paths"]["model"])
    assert client.post("/predict", json=SAMPLE).json()["shortlist_cutoff"] == pytest.approx(
        infer.model_threshold(model))


@pytest.mark.parametrize("change", [
    lambda r: r.pop("country"),                      # missing field
    lambda r: r.update(backers=10),                  # leakage column is not part of the contract
    lambda r: r.update(usd_goal_real=-5),            # goal must be positive
    lambda r: r.update(launched="yesterday"),        # not a date
])
def test_unit_contract_violations_return_422(client, change):
    record = dict(SAMPLE["records"][0])
    change(record)
    assert client.post("/predict", json={"records": [record]}).status_code == 422


def test_unit_empty_batch_returns_422(client):
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_unit_business_rules_return_422_with_reason(client):
    late = dict(SAMPLE["records"][0], deadline="2017-12-01")  # deadline before launch
    response = client.post("/predict", json={"records": [late]})
    assert response.status_code == 422 and "duration_days" in response.json()["detail"]
    twins = [SAMPLE["records"][0], SAMPLE["records"][0]]
    response = client.post("/predict", json={"records": twins})
    assert response.status_code == 422 and "duplicate" in response.json()["detail"]


def test_unit_unexpected_error_returns_500(client, monkeypatch):
    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(api, "score_campaigns", broken)
    assert client.post("/predict", json=SAMPLE).status_code == 500


def test_unit_missing_model_gives_503(trained, tmp_path, monkeypatch):
    cfg = dict(trained[1], paths={**trained[1]["paths"], "model": str(tmp_path / "missing.joblib")})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(api, "CONFIG_PATH", path)
    with TestClient(api.app) as test_client:
        health = test_client.get("/health")
        assert health.status_code == 503 and health.json()["detail"]["model_version"] == "startup_error"
        assert test_client.post("/predict", json=SAMPLE).status_code == 503


def test_unit_model_from_registry_when_asked(trained, monkeypatch):
    def fake_download(cfg, alias, output):
        shutil.copyfile(cfg["paths"]["model"], output)
        return "kickstarter_success_model:v5"

    monkeypatch.setattr(api, "CONFIG_PATH", trained[0])
    monkeypatch.setenv("MODEL_SOURCE", "wandb")
    monkeypatch.setattr(api.registry, "download_by_alias", fake_download)
    with TestClient(api.app) as test_client:
        assert test_client.post("/predict", json=SAMPLE).json()["model_version"] == "kickstarter_success_model:v5"


# ---------- unit: monitoring buffer ----------
def test_unit_full_batches_go_to_monitoring(client, sent_batches):
    client.post("/predict", json=SAMPLE)  # 3 records, batch size 2 in the test config
    assert len(sent_batches) == 1 and len(sent_batches[0]) == 3
    row = sent_batches[0][0]
    assert {"correlation_id", "model_version", "probability", "prediction", "ID"} <= set(row)
    assert "name" not in row  # api.monitoring_exclude keeps personal text out of W&B
    assert not api.LOG_BUFFER


def test_unit_partial_batch_waits_then_flushes_at_shutdown(trained, monkeypatch, sent_batches):
    monkeypatch.setattr(api, "CONFIG_PATH", trained[0])
    api.LOG_BUFFER.clear()
    with TestClient(api.app) as test_client:
        test_client.post("/predict", json={"records": SAMPLE["records"][:1]})
        assert not sent_batches and len(api.LOG_BUFFER) == 1
    assert len(sent_batches) == 1 and not api.LOG_BUFFER


def test_unit_flush_without_background_tasks_sends_now(sent_batches):
    api.LOG_BUFFER[:] = [{"prediction": 1, "probability": 0.9}]
    api.flush_buffer({"api": {"log_batch_size": 1}})
    assert sent_batches == [[{"prediction": 1, "probability": 0.9}]]


# ---------- integration: no training-serving skew ----------
def test_integration_live_scores_equal_batch_scores(client, trained):
    _, cfg, new = trained
    batch = pd.read_csv(cfg["paths"]["predictions"]).set_index("ID")
    live = client.post("/predict", json={"records": new}).json()["predictions"]
    for item in live:
        assert item["probability"] == pytest.approx(batch.loc[item["ID"], "probability"])
        assert int(item["shortlisted"]) == batch.loc[item["ID"], "prediction"]
