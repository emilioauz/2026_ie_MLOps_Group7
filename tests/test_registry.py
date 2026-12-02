"""Tests for src/registry.py: resolving the MLflow alias prod to a concrete model version, offline."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src import registry


class FakeRegistry:
    """Stands in for registry.MlflowRegistry; remembers what it was asked for."""

    def __init__(self, version="3", files=("model.joblib",), error=None, as_file=False):
        self.version, self.files, self.error, self.as_file = version, files, error, as_file
        self.asked = None

    def get_model_version_by_alias(self, name, alias):
        self.asked = (name, alias)
        if self.error:
            raise self.error
        return SimpleNamespace(version=self.version, source="runs:/abc/model")

    def download(self, source, dst_path):
        assert source == "runs:/abc/model"
        folder = Path(dst_path) / "model"
        folder.mkdir()
        for name in self.files:
            (folder / name).write_bytes(b"model-bytes")
        return str(folder / self.files[0]) if self.as_file else str(folder)


@pytest.fixture
def cfg(make_config):
    """Config with the registry names set."""
    return make_config()[1]


# ---------- unit ----------
def test_unit_registry_settings_read_names(cfg):
    assert registry.registry_settings(cfg) == {"model_name": "kickstarter_success_model",
                                               "model_file": "model.joblib"}


def test_unit_registry_settings_missing_names_raise():
    with pytest.raises(ValueError, match="missing"):
        registry.registry_settings({"mlflow": {"registered_model_name": "m"}, "paths": {}})


def test_unit_model_uri_uses_alias_syntax():
    assert registry.model_uri("kickstarter_success_model", "prod") == "models:/kickstarter_success_model@prod"


def test_unit_download_copies_file_and_reports_concrete_version(cfg, tmp_path):
    client = FakeRegistry("7")
    output = tmp_path / "models" / "model.joblib"
    assert registry.download_by_alias(cfg, "prod", output, client=client) == "kickstarter_success_model:v7"
    assert output.read_bytes() == b"model-bytes"
    assert client.asked == ("kickstarter_success_model", "prod")


def test_unit_download_accepts_a_single_file_path(cfg, tmp_path):
    output = tmp_path / "m.joblib"
    registry.download_by_alias(cfg, "prod", output, client=FakeRegistry(as_file=True))
    assert output.read_bytes() == b"model-bytes"


def test_unit_alias_defaults_to_environment_then_config(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_MODEL_ALIAS", raising=False)  # a developer's shell must not change the default
    client = FakeRegistry()
    registry.download_by_alias(cfg, None, tmp_path / "m.joblib", client=client)
    assert client.asked[1] == "prod"  # no mlflow.release_alias in the test config: the default
    cfg["mlflow"]["release_alias"] = "candidate"
    registry.download_by_alias(cfg, None, tmp_path / "m.joblib", client=client)
    assert client.asked[1] == "candidate"  # mlflow.release_alias
    monkeypatch.setenv("MLFLOW_MODEL_ALIAS", "staging")
    registry.download_by_alias(cfg, None, tmp_path / "m.joblib", client=client)
    assert client.asked[1] == "staging"


def test_unit_unknown_alias_exits_with_clear_message(cfg, tmp_path):
    with pytest.raises(SystemExit, match="Set the alias on a gated version"):
        registry.download_by_alias(cfg, "prod", tmp_path / "m.joblib", client=FakeRegistry(error=RuntimeError("404")))


@pytest.mark.parametrize("files, as_file", [(("x.txt",), False), (("x.txt",), True)])
def test_unit_version_without_model_file_exits(cfg, tmp_path, files, as_file):
    with pytest.raises(SystemExit, match="no file named model.joblib"):
        registry.download_by_alias(cfg, "prod", tmp_path / "m.joblib",
                                   client=FakeRegistry(files=files, as_file=as_file))


def test_unit_missing_tracking_uri_raises(cfg, tmp_path):
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        registry.download_by_alias(cfg, "prod", tmp_path / "m.joblib")


def test_unit_default_client_is_mlflow(cfg, tmp_path, monkeypatch):
    import mlflow  # pylint: disable=import-outside-toplevel
    import mlflow.artifacts  # pylint: disable=import-outside-toplevel

    calls = {}

    class FakeClient:  # pylint: disable=too-few-public-methods
        def __init__(self, tracking_uri):
            calls["client_uri"] = tracking_uri

        def get_model_version_by_alias(self, name, alias):
            calls["alias"] = (name, alias)
            return SimpleNamespace(version="1", source="runs:/abc/model")

    def fake_download(artifact_uri, dst_path, tracking_uri):
        calls["download"] = (artifact_uri, tracking_uri)
        (Path(dst_path) / "model.joblib").write_bytes(b"m")
        return dst_path

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
    monkeypatch.setattr(mlflow, "MlflowClient", FakeClient)
    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", fake_download)
    assert registry.download_by_alias(cfg, "prod", tmp_path / "m.joblib") == "kickstarter_success_model:v1"
    assert calls == {"client_uri": "https://dagshub.com/o/r.mlflow",
                     "alias": ("kickstarter_success_model", "prod"),
                     "download": ("runs:/abc/model", "https://dagshub.com/o/r.mlflow")}


# ---------- integration: what tracking registers, the registry finds and the model loads ----------
def test_integration_registered_version_downloads_and_loads(make_config, fake_mlflow, tmp_path):
    from src import tracking, utils  # pylint: disable=import-outside-toplevel

    _, cfg = make_config(mlflow={"enabled": True})
    model_file = tmp_path / "trained" / "model.joblib"
    utils.save_model({"kind": "fake-model"}, model_file)
    run = tracking.start_run(cfg, tmp_path)
    tracking.log_file_artifact(run, name="kickstarter_success_model", artifact_type="model",
                               file_path=model_file, description="gated")

    class AliasedRegistry(FakeRegistry):
        """Resolves the alias to the version tracking registered, and serves the trained file."""

        def get_model_version_by_alias(self, name, alias):
            return fake_mlflow.registered[name][0]  # a person set prod on version 1

        def download(self, source, dst_path):
            assert source.startswith("runs:/") and source.endswith("/model")
            return str(model_file.parent)

    output = tmp_path / "served" / "model.joblib"
    assert registry.download_by_alias(cfg, None, output, client=AliasedRegistry()) == "kickstarter_success_model:v1"
    assert utils.load_model(output) == {"kind": "fake-model"}
