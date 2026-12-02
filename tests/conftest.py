"""Shared, offline test setup.

- Every test runs with MLflow switched off (MLFLOW_TRACKING_URI empty) and no real secrets, so the
  suite passes on a laptop without an account and in CI without network access to DagsHub
- ``raw_campaigns`` builds synthetic campaigns in the raw Kickstarter layout with a learnable signal
- ``make_config`` writes a config like the team's, with every path inside tmp_path and a small model
- ``fake_mlflow`` switches tracking on against an in-memory MLflow server (FakeMlflowClient), so the
  tracking code runs for real without any network
Never the real CSV: tests must be fast, deterministic and free of real data.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may reach MLflow or read a developer's real keys from the environment.

    The MLflow names are set to "" rather than deleted: load_dotenv(override=False) in main.py and
    api.py then keeps them empty even when a developer has a real .env file.
    """
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
                 "MLFLOW_MODEL_ALIAS"):
        monkeypatch.setenv(name, "")
    for name in ("MODEL_VERSION", "GIT_COMMIT", "MODEL_SOURCE"):
        monkeypatch.delenv(name, raising=False)


def build_raw_campaigns(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Synthetic campaigns with the raw Kickstarter columns; games with smaller goals succeed more."""
    rng = np.random.default_rng(seed)
    goal = np.round(rng.uniform(10_000, 80_000, n), 2)
    games = rng.random(n) < 0.5
    success = (games & (goal < 50_000)) | (rng.random(n) < 0.15)
    launched = pd.Timestamp("2014-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), "D")
    return pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "name": [f"Campaign number {i}" for i in range(n)],
            "category": np.where(games, "Tabletop Games", "Rock"),
            "main_category": np.where(games, "Games", "Music"),
            "deadline": (launched + pd.to_timedelta(30, "D")).strftime("%Y-%m-%d"),
            "launched": launched.strftime("%Y-%m-%d %H:%M:%S"),
            "state": np.where(success, "successful", "failed"),
            "backers": rng.integers(0, 100, n),
            "country": rng.choice(["US", "GB"], n),
            "usd_goal_real": goal,
        }
    )


def build_config(tmp_path: Path) -> dict:
    """A config like the team's, with every path inside tmp_path and a small, fast model."""
    out = tmp_path / "out"
    return {
        "paths": {
            "raw_data": str(tmp_path / "raw.csv"),
            "clean_data": str(out / "clean.csv"),
            "inference_data": str(tmp_path / "new_campaigns.csv"),
            "model": str(out / "model.joblib"),
            "predictions": str(out / "predictions.csv"),
            "metrics": str(out / "metrics.json"),
            "log_file": str(out / "pipeline.log"),
        },
        "logging": {"level": "INFO"},
        "data": {
            "id_column": "ID",
            "state_column": "state",
            "target_column": "success",
            "training_states": {"successful": 1, "failed": 0},
            "inference_states": ["live"],
            "problem_type": "classification",
        },
        "cleaning": {
            "first_valid_year": 2009,
            "broken_country": 'N,0"',
            "min_goal_usd": 1.0,
            "min_investable_goal_usd": 10000,
            "leakage_columns": ["backers"],
            "columns": {
                "launched": "launched",
                "deadline": "deadline",
                "goal": "usd_goal_real",
                "name": "name",
                "country": "country",
            },
            "derived": {
                "goal": "goal_usd",
                "duration": "duration_days",
                "month": "launch_month",
                "year": "launch_year",
                "name_words": "name_words",
            },
        },
        "validation": {
            "required_columns": ["ID", "main_category", "country", "goal_usd", "duration_days"],
            "positive_columns": ["goal_usd"],
            "duration_column": "duration_days",
            "duration_range": [1, 92],
            "year_column": "launch_year",
            "launch_year_range": [2009, 2030],
        },
        "features": {
            "numeric": ["goal_usd", "duration_days", "launch_month", "launch_year", "name_words"],
            "log": ["goal_usd"],
            "categorical": ["main_category", "category", "country"],
            "rare_category_minimum": 5,
        },
        "split": {"test_size": 0.2, "val_size": 0.2, "random_state": 42, "stratify": True},
        "model": {"type": "random_forest", "params": {"n_estimators": 20}, "random_state": 42},
        "evaluation": {
            "metric": "roc_auc",
            "threshold": 0.70,
            "direction": "higher_is_better",
            "shortlist_share": 0.1,
            "evaluate_on_test": True,
        },
        "mlflow": {
            "enabled": False,
            "experiment_name": "kickstarter-test",
            "registered_model_name": "kickstarter_success_model",
            "release_alias": "prod",
        },
        "api": {"log_batch_size": 2, "monitoring_exclude": ["name"]},
    }


@pytest.fixture
def raw_campaigns() -> Callable[..., pd.DataFrame]:
    """Factory fixture: ``raw_campaigns(n=120, seed=0)`` returns synthetic raw campaigns."""
    return build_raw_campaigns


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., tuple[Path, dict]]:
    """Factory fixture: ``make_config(**section_updates)`` writes config.yaml and returns (path, dict).

    Each keyword replaces keys inside that top-level section, e.g. ``make_config(evaluation={"threshold": 1})``.
    """

    def _make(**updates: dict) -> tuple[Path, dict]:
        cfg = build_config(tmp_path)
        for section, values in updates.items():
            cfg.setdefault(section, {}).update(values)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path, cfg

    return _make


class FakeMlflowClient:
    """In-memory stand-in for ``mlflow.MlflowClient``: records runs, files and registered versions."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self.registered: dict[str, list[SimpleNamespace]] = {}

    def get_experiment_by_name(self, name: str) -> SimpleNamespace | None:
        return SimpleNamespace(experiment_id=self.experiments[name]) if name in self.experiments else None

    def create_experiment(self, name: str) -> str:
        self.experiments[name] = str(len(self.experiments))
        return self.experiments[name]

    def create_run(self, experiment_id: str, run_name: str | None = None,
                   tags: dict | None = None) -> SimpleNamespace:
        run_id = f"run{len(self.runs)}"
        self.runs[run_id] = {"experiment_id": experiment_id, "name": run_name, "tags": dict(tags or {}),
                             "params": {}, "metrics": {}, "artifacts": [], "tables": {}, "figures": [],
                             "dicts": {}, "status": "RUNNING"}
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id, run_name=run_name or run_id))

    def log_batch(self, run_id: str, metrics=(), params=()) -> None:
        self.runs[run_id]["metrics"].update({metric.key: metric.value for metric in metrics})
        self.runs[run_id]["params"].update({param.key: param.value for param in params})

    def log_table(self, run_id: str, data: pd.DataFrame, artifact_file: str) -> None:
        self.runs[run_id]["tables"][artifact_file] = len(data)

    def log_figure(self, run_id: str, figure: Any, artifact_file: str) -> None:
        assert hasattr(figure, "savefig")  # a real matplotlib figure
        self.runs[run_id]["figures"].append(artifact_file)

    def log_artifact(self, run_id: str, local_path: str, artifact_path: str | None = None) -> None:
        self.runs[run_id]["artifacts"].append((artifact_path, Path(local_path).name))

    def log_dict(self, run_id: str, dictionary: dict, artifact_file: str) -> None:
        self.runs[run_id]["dicts"][artifact_file] = dictionary

    def get_registered_model(self, name: str) -> SimpleNamespace:
        from mlflow.exceptions import MlflowException  # pylint: disable=import-outside-toplevel

        if name not in self.registered:
            raise MlflowException(f"Registered Model with name={name} not found")
        return SimpleNamespace(name=name)

    def create_registered_model(self, name: str, description: str | None = None) -> None:
        self.registered[name] = []

    def create_model_version(self, name: str, source: str, run_id: str | None = None,
                             tags: dict | None = None, description: str | None = None) -> SimpleNamespace:
        version = SimpleNamespace(version=str(len(self.registered[name]) + 1), source=source, run_id=run_id,
                                  tags=dict(tags or {}), description=description)
        self.registered[name].append(version)
        return version

    def set_terminated(self, run_id: str, status: str | None = None) -> None:
        self.runs[run_id]["status"] = status


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> FakeMlflowClient:
    """Switch tracking on (a fake MLFLOW_TRACKING_URI) and route every MLflow call to one fake client."""
    import mlflow  # pylint: disable=import-outside-toplevel

    client = FakeMlflowClient()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.invalid")
    monkeypatch.setattr(mlflow, "MlflowClient", lambda tracking_uri=None: client)
    return client
