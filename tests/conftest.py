"""Shared, offline test setup.

- Every test runs with MLflow tracking switched off and no real secrets (the MLFLOW_* variables are
  removed), so the suite passes on a laptop without a DagsHub account and in CI without reaching DagsHub
- ``raw_campaigns`` builds synthetic campaigns in the raw Kickstarter layout with a learnable signal
- ``make_config`` writes a config like the team's, with every path inside tmp_path and a small model
Never the real CSV: tests must be fast, deterministic and free of real data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may reach DagsHub's MLflow server or read a developer's real keys from the environment."""
    for name in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MODEL_VERSION",
        "GIT_COMMIT",
        "MODEL_SOURCE",
    ):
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
            "alias": "prod",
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
