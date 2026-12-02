"""Tests for scripts/fetch_prod_model.py: the release step that downloads the promoted model."""

import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_prod_model.py"


def _load_script():
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("fetch_prod_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = _load_script()


class FakeRegistry:
    """Stands in for registry.MlflowRegistry: version 4 carries the alias and holds model.joblib."""

    def __init__(self):
        self.asked = None

    def get_model_version_by_alias(self, name, alias):
        self.asked = (name, alias)
        return SimpleNamespace(version="4", source="runs:/abc/model")

    def download(self, source, dst_path):  # pylint: disable=unused-argument
        (Path(dst_path) / "model.joblib").write_bytes(b"m")
        return dst_path


@pytest.fixture(autouse=True)
def ignore_local_env_file(monkeypatch):
    """A developer's .env must not leak into the tests (e.g. a real MLFLOW_TRACKING_URI)."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: False)


@pytest.fixture
def config_file(make_config):
    """config.yaml with the registry names."""
    return make_config()[0]


def test_unit_write_github_output_appends_line(tmp_path):
    output = tmp_path / "gh_output"
    fetch.write_github_output("m:v1", str(output))
    fetch.write_github_output("m:v2", str(output))
    assert output.read_text(encoding="utf-8") == "MODEL_VERSION=m:v1\nMODEL_VERSION=m:v2\n"


def test_unit_write_github_output_outside_actions_does_nothing(tmp_path):
    fetch.write_github_output("m:v1", None)
    assert not list(tmp_path.iterdir())


def test_integration_main_downloads_and_reports(config_file, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    output = tmp_path / "out" / "model.joblib"
    client = FakeRegistry()
    version = fetch.main(["--config", str(config_file), "--alias", "prod", "--output", str(output)],
                         client=client)
    assert client.asked == ("kickstarter_success_model", "prod")
    assert version == "kickstarter_success_model:v4" and output.read_bytes() == b"m"
    assert "MODEL_VERSION=kickstarter_success_model:v4" in capsys.readouterr().out
    assert (tmp_path / "gh_output").read_text(encoding="utf-8").strip().endswith(":v4")


def test_integration_main_defaults_alias_and_output_from_config(config_file, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MLFLOW_MODEL_ALIAS", raising=False)
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    client = FakeRegistry()
    fetch.main(["--config", str(config_file)], client=client)
    assert Path(cfg["paths"]["model"]).read_bytes() == b"m"
    assert client.asked[1] == "prod"  # default alias (no mlflow.release_alias in the test config)


def test_integration_main_missing_tracking_uri_raises(config_file):
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        fetch.main(["--config", str(config_file)])


def test_unit_main_runs_without_python_dotenv(config_file, tmp_path, monkeypatch):
    """The release job installs only mlflow-skinny: without python-dotenv the script still works."""
    monkeypatch.setitem(sys.modules, "dotenv", None)  # makes "from dotenv import ..." raise ImportError
    output = tmp_path / "m.joblib"
    assert fetch.main(["--config", str(config_file), "--output", str(output)],
                      client=FakeRegistry()) == "kickstarter_success_model:v4"
    assert output.read_bytes() == b"m"


def test_unit_main_puts_repo_root_on_the_path(config_file, tmp_path, monkeypatch):
    """Run as "python scripts/fetch_prod_model.py", only scripts/ is on sys.path; main() adds the repo root."""
    root = str(fetch.REPO_ROOT)
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != root])
    fetch.main(["--config", str(config_file), "--output", str(tmp_path / "m.joblib")], client=FakeRegistry())
    assert sys.path[0] == root


def test_integration_script_entry_point_fails_cleanly(config_file, monkeypatch):
    """Run as a script with no MLFLOW_TRACKING_URI, it stops with a readable FAILED message (exit code 1)."""
    monkeypatch.setattr(sys, "argv", ["fetch_prod_model.py", "--config", str(config_file)])
    with pytest.raises(SystemExit, match="FAILED: MLFLOW_TRACKING_URI is not set"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
