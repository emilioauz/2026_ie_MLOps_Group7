"""
tracking.py  [Experiment tracking and monitoring: MLflow on DagsHub]
====================================================================
Purpose   Record every training run (settings, lineage, metrics, plots, the gated model) and
          the API's live predictions, so any model can be traced back to its code and data
Input     config.yaml (mlflow section), metrics, files and prediction rows from main.py and api.py
Output    MLflow runs in the experiment of config.yaml and registered model versions
          (e.g. kickstarter_success_model version 3)
Called by main.py (training runs) and api.py (batches of live predictions)

Why it matters
- Lineage: each run is tagged with the Git commit and the md5 of the raw data (from its DVC
  pointer), so "where did this model come from?" always has an answer
- Only a model that passed the quality gate reaches log_file_artifact (main.py stops before it
  otherwise), and only that call registers a new model version
- Tracking is optional: it is on only when config.yaml says mlflow.enabled AND the environment
  names a server (MLFLOW_TRACKING_URI). CI and the tests set no server. An unreachable server
  switches tracking off for that run with a warning; the pipeline carries on
- Every function accepts ``run=None`` and then does nothing
- Monitoring must never break serving: log_prediction_batch logs an error instead of raising
- Reading the registry (resolve the alias prod, download a version) lives in registry.py

Login     MLflow reads MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD (DagsHub user and
          token) from the environment by itself; they are never passed around in code

Tests     tests/test_tracking.py
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException
from sklearn.metrics import auc, precision_recall_curve, roc_curve

logger = logging.getLogger(__name__)

MAX_PARAM_LENGTH = 500  # the smallest limit across MLflow servers; longer values are cut


@dataclass
class TrackedRun:
    """An open MLflow run: the client that talks to the server and the run's ID."""

    client: Any
    run_id: str
    name: str


def _mlflow_cfg(cfg: dict) -> dict:
    """Return the mlflow section of config.yaml, or an empty dict when it is missing."""
    value = cfg.get("mlflow")
    return value if isinstance(value, dict) else {}


def setting(cfg: dict, key: str, default: Any = None) -> Any:
    """Return ``mlflow.<key>`` from config.yaml, or ``default`` when it is not set.

    Args:
        cfg: Configuration dictionary.
        key: Name inside the mlflow section, e.g. "registered_model_name".
        default: Value returned when the key is missing.

    Returns:
        The configured value or ``default``.
    """
    return _mlflow_cfg(cfg).get(key, default)


def tracking_uri() -> str:
    """Return MLFLOW_TRACKING_URI from the environment, or "" when it is not set."""
    return os.getenv("MLFLOW_TRACKING_URI", "").strip()


def tracking_enabled(cfg: dict) -> bool:
    """True when config.yaml switches MLflow on and the environment names a tracking server.

    Args:
        cfg: Configuration dictionary.

    Returns:
        ``mlflow.enabled`` and a non-empty MLFLOW_TRACKING_URI.

    Why: CI and the tests set no MLFLOW_TRACKING_URI, so they never need an account or a token.
    """
    return bool(setting(cfg, "enabled", False)) and bool(tracking_uri())


def git_commit(repo_root: Path) -> str:
    """Return the commit the code was run from.

    Args:
        repo_root: Any folder inside the Git checkout.

    Returns:
        The commit SHA; ``GITHUB_SHA`` when git is unavailable; "unknown" otherwise.

    Why: a model version must name the exact code that produced it.
    """
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                                text=True, check=True, timeout=10)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return os.getenv("GITHUB_SHA", "unknown")


def dvc_pointer_md5(data_path: Path) -> str:
    """Return the md5 that the DVC pointer ``<data_path>.dvc`` records for a data file.

    Args:
        data_path: A DVC-tracked file, e.g. data/raw/ks-projects-201801.csv.

    Returns:
        The md5 in the pointer, or "unknown" when there is no readable pointer.

    Why: the md5 names the exact data version on DagsHub; ``dvc pull`` at that commit restores it.
    """
    pointer = Path(f"{data_path}.dvc")
    try:
        outs = (yaml.safe_load(pointer.read_text(encoding="utf-8")) or {}).get("outs") or [{}]
        return str(outs[0].get("md5") or "unknown")
    except (OSError, yaml.YAMLError, AttributeError, IndexError):
        return "unknown"


def run_lineage(cfg: dict, project_root: Path) -> dict[str, str]:
    """Build the lineage record stored on every training run.

    Args:
        cfg: Configuration (paths.raw_data names the raw file).
        project_root: Repository root.

    Returns:
        ``{"git_commit": <sha>, "raw_data_md5": <md5>}``.
    """
    raw = str((cfg.get("paths") or {}).get("raw_data") or "")
    return {
        "git_commit": git_commit(project_root),
        "raw_data_md5": dvc_pointer_md5(Path(project_root) / raw) if raw else "unknown",
    }


def flatten(values: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten a nested dictionary into ``{"section.key": "value"}`` strings.

    Args:
        values: Nested dictionary, e.g. the whole config or the metrics report.
        prefix: Text put before every key (used by the recursion).

    Returns:
        One entry per leaf, values as text cut to MAX_PARAM_LENGTH characters.

    Why: MLflow params and tags are flat text; a dotted key keeps the config's structure readable.
    """
    flat: dict[str, str] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = str(value)[:MAX_PARAM_LENGTH]
    return flat


def _client() -> Any:
    """Create an MLflow client for the server in MLFLOW_TRACKING_URI."""
    return mlflow.MlflowClient(tracking_uri=tracking_uri())


def _open_run(client: Any, cfg: dict, run_name: str | None, tags: dict[str, str]) -> TrackedRun:
    """Create a run in the experiment of config.yaml (the experiment is created the first time)."""
    name = setting(cfg, "experiment_name")
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    run = client.create_run(experiment_id, run_name=run_name, tags=tags)
    return TrackedRun(client, run.info.run_id, run.info.run_name)


def start_run(cfg: dict, project_root: Path) -> TrackedRun | None:
    """Open an MLflow training run that stores the whole config as params plus its lineage tags.

    Args:
        cfg: Configuration; the mlflow section names the experiment, run name, tags and notes.
        project_root: Repository root, used to read the Git commit and the DVC pointer.

    Returns:
        The open run, or None when tracking is off or the server cannot be reached (then every
        other function does nothing and the pipeline runs exactly the same).
    """
    if not tracking_enabled(cfg):
        logger.info("MLflow tracking is off, the pipeline continues without it")
        return None
    ml_cfg = _mlflow_cfg(cfg)
    lineage = run_lineage(cfg, project_root)
    tags = {str(key): str(value) for key, value in (ml_cfg.get("tags") or {}).items()}
    tags.update(lineage)
    tags["job_type"] = str(ml_cfg.get("job_type") or "training-pipeline")
    if ml_cfg.get("notes"):
        tags["mlflow.note.content"] = str(ml_cfg["notes"])  # the run's description in the MLflow UI
    try:
        client = _client()
        run = _open_run(client, cfg, ml_cfg.get("run_name") or None, tags)
        params = [Param(key, value) for key, value in flatten(cfg).items()]
        client.log_batch(run.run_id, params=params)
    except Exception as error:  # pylint: disable=broad-exception-caught  # offline: carry on untracked
        logger.warning("MLflow server not reachable, the pipeline continues without tracking: %s",
                       error)
        return None
    logger.info("MLflow run %s started | commit=%s | raw_data_md5=%s",
                run.name, lineage["git_commit"], lineage["raw_data_md5"])
    return run


def log_metrics(run: TrackedRun | None, metrics: dict[str, float], prefix: str = "") -> None:
    """Log numbers to the run, e.g. validation metrics under ``prefix="val/"``.

    Args:
        run: Open run, or None (then nothing happens).
        metrics: Flat dictionary of numbers.
        prefix: Text put before every key, so validation and test numbers do not collide.
    """
    if run is None:
        return
    now = int(time.time() * 1000)
    values = [Metric(f"{prefix}{key}", float(value), now, 0) for key, value in metrics.items()]
    run.client.log_batch(run.run_id, metrics=values)


def log_table(run: TrackedRun | None, key: str, df: pd.DataFrame) -> None:
    """Log a small DataFrame as a table (shown in the run's Artifacts and Evaluation tabs).

    Args:
        run: Open run, or None (then nothing happens).
        key: Table name, e.g. "tables/predictions_preview" (saved as <key>.json).
        df: Rows to show; an empty frame logs nothing.
    """
    if run is None or df is None or df.empty:
        return
    run.client.log_table(run.run_id, data=df, artifact_file=f"{key}.json")


def _curve_figure(x_values: Any, y_values: Any, labels: tuple[str, str], title: str) -> Any:
    """Draw one curve on a matplotlib Figure (no pyplot, so no display is ever needed)."""
    from matplotlib.figure import Figure  # pylint: disable=import-outside-toplevel  # training only

    figure = Figure(figsize=(5, 5))
    axes = figure.add_subplot()
    axes.plot(x_values, y_values)
    axes.set(xlabel=labels[0], ylabel=labels[1], title=title, xlim=(0, 1), ylim=(0, 1.02))
    return figure


def log_validation_plots(run: TrackedRun | None, y_true: pd.Series, proba: Any,
                         class_names: list[str] | None = None) -> None:
    """Log the validation ROC and precision-recall curves as images.

    Args:
        run: Open run, or None (then nothing happens).
        y_true: True 0/1 labels of the validation split.
        proba: ``predict_proba`` output for the same rows (two columns; column 1 = class 1).
        class_names: Labels for the two classes, e.g. ["failed", "successful"].
    """
    if run is None:
        return
    positive = list(class_names)[1] if class_names else "1"
    scores = np.asarray(proba)[:, 1]
    fpr, tpr, _ = roc_curve(list(y_true), scores)
    precision, recall, _ = precision_recall_curve(list(y_true), scores)
    roc = _curve_figure(fpr, tpr, ("False positive rate", "True positive rate"),
                        f"Validation ROC ({positive}), AUC {auc(fpr, tpr):.3f}")
    pr_curve = _curve_figure(recall, precision, ("Recall", "Precision"),
                             f"Validation precision-recall ({positive})")
    run.client.log_figure(run.run_id, roc, "plots/roc_curve_val.png")
    run.client.log_figure(run.run_id, pr_curve, "plots/pr_curve_val.png")


def _register_model(run: TrackedRun, name: str, artifact_path: str, description: str,
                    metadata: dict[str, Any]) -> str:
    """Register the logged model folder as a new version of the registered model ``name``."""
    client = run.client
    try:
        client.get_registered_model(name)
    except MlflowException:  # not registered yet: the first gated model creates it
        client.create_registered_model(name, description="Gated Kickstarter success models")
    version = client.create_model_version(name, f"runs:/{run.run_id}/{artifact_path}",
                                          run_id=run.run_id, tags=flatten(metadata),
                                          description=description)
    concrete = f"{name}:v{version.version}"
    logger.info("Registered %s; a person sets the alias prod to release it", concrete)
    return concrete


# pylint: disable-next=too-many-arguments  # all but run are keyword-only, named at the call
def log_file_artifact(run: TrackedRun | None, *, name: str, artifact_type: str, file_path: Path,
                      description: str, metadata: dict[str, Any] | None = None) -> str | None:
    """Store one file (model, predictions) on the run; a "model" also becomes a registered version.

    Args:
        run: Open run, or None (then nothing happens).
        name: Registered model name for a model (e.g. "kickstarter_success_model"); a label
            otherwise.
        artifact_type: "model" (logged AND registered) or e.g. "predictions" (logged only).
        file_path: File to upload; it goes to the run folder ``<artifact_type>/``.
        description: One line shown in MLflow (the model version's description).
        metadata: Facts stored with the file (cutoff, metrics, gate, lineage): a JSON file next to
            it and, for a model, flat tags on the version so they can be searched.

    Returns:
        The concrete registered version, e.g. "kickstarter_success_model:v3", for a model;
        None otherwise.

    Why: main.py calls this only after the quality gate passed, so the registry holds only gated
    models. The release workflow later downloads the version a person gave the alias ``prod``.
    """
    if run is None:
        return None
    run.client.log_artifact(run.run_id, str(file_path), artifact_path=artifact_type)
    if metadata:
        run.client.log_dict(run.run_id, metadata, f"{artifact_type}/{name}_metadata.json")
    logger.info("Logged %s to MLflow run %s (%s)", Path(file_path).name, run.name, artifact_type)
    if artifact_type != "model":
        return None
    return _register_model(run, name, artifact_type, description, metadata or {})


def finish_run(run: TrackedRun | None, exit_code: int = 0) -> None:
    """Close the run; exit_code 1 marks it as FAILED in MLflow.

    Args:
        run: Open run, or None (then nothing happens).
        exit_code: 0 for success, 1 when the pipeline stopped (e.g. the quality gate).
    """
    if run is None:
        return
    run.client.set_terminated(run.run_id, status="FINISHED" if exit_code == 0 else "FAILED")


def log_prediction_batch(cfg: dict, rows: list[dict[str, Any]]) -> None:
    """Send one batch of live API predictions to MLflow, in its own run (job_type inference-batch).

    Args:
        cfg: Configuration (mlflow.experiment_name, mlflow.enabled).
        rows: Prediction rows buffered by the API (inputs, probability, decision, model version).

    Returns:
        None. Never raises: monitoring must not break serving.

    Why: the batch's flagged share should stay near the shortlist share (10 %). A batch far from it
    is the first sign that new campaigns no longer look like the training data (drift).
    """
    if not rows or not tracking_enabled(cfg):
        return
    try:
        frame = pd.DataFrame(rows)
        run = _open_run(_client(), cfg, f"inference-batch-{int(time.time())}",
                        {"job_type": "inference-batch"})
        log_table(run, "inference_logs", frame)
        log_metrics(run, {"batch_size": len(frame),
                          "flagged_share": float(frame["prediction"].mean()),
                          "mean_probability": float(frame["probability"].mean())},
                    prefix="monitoring/")
        finish_run(run)
        logger.info("Sent %s prediction logs to MLflow", len(frame))
    except Exception as error:  # pylint: disable=broad-exception-caught
        logger.error("Could not send prediction logs to MLflow: %s", error)
