"""
registry.py  [Model registry: read only]
========================================
Purpose   Resolve an MLflow alias (``prod``) to a concrete registered model version and download
          its model file
Input     config.yaml (mlflow.registered_model_name, paths.model), MLFLOW_TRACKING_URI (+ the
          DagsHub login in MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD), and an alias
Output    The model file on disk + its concrete version, e.g. "kickstarter_success_model:v3"
Called by scripts/fetch_prod_model.py (release workflow) and api.py (only when MODEL_SOURCE=mlflow)

Why it matters
- "Promote with a label, ship with a release": a PERSON sets the alias ``prod`` on a registered
  version in the MLflow UI to choose the model (models:/kickstarter_success_model@prod); the
  release then bakes THAT version into the Docker image. Moving the alias deploys nothing
- The alias moves; the version it points to does not. We always report the concrete version, so
  /health and the logs say exactly which model answered
- Read only: this module never logs, registers or moves anything (writing lives in tracking.py)

Tests     tests/test_registry.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

SOURCE_NAME = "mlflow"  # MODEL_SOURCE value that makes the API load from the registry


def registry_settings(cfg: dict) -> dict[str, str]:
    """Read the registry names from config.yaml.

    Args:
        cfg: Configuration dictionary.

    Returns:
        ``{"model_name", "model_file"}``: the registered model name, and the file name inside
        each version (the name of paths.model).

    Raises:
        ValueError: If either is missing.
    """
    mlflow_cfg = cfg.get("mlflow") or {}
    settings = {
        "model_name": str(mlflow_cfg.get("registered_model_name") or ""),
        "model_file": Path(str((cfg.get("paths") or {}).get("model") or "")).name,
    }
    missing = [key for key, value in settings.items() if not value]
    if missing:
        raise ValueError("config.yaml needs mlflow.registered_model_name and paths.model for the "
                         f"registry; missing: {missing}")
    return settings


def model_uri(model_name: str, alias: str) -> str:
    """Build the MLflow reference of a labelled model.

    Args:
        model_name: Registered model name.
        alias: Alias, e.g. "prod".

    Returns:
        e.g. "models:/kickstarter_success_model@prod".
    """
    return f"models:/{model_name}@{alias}"


class MlflowRegistry:
    """The two registry calls we need, on a real MLflow server (tests pass a fake instead)."""

    def __init__(self, tracking_uri: str) -> None:
        """Connect to the server; MLflow reads the login from MLFLOW_TRACKING_USERNAME/PASSWORD.

        Args:
            tracking_uri: MLFLOW_TRACKING_URI, e.g. https://dagshub.com/<owner>/<repo>.mlflow.
        """
        import mlflow  # pylint: disable=import-outside-toplevel  # only needed for a real download

        self.tracking_uri = tracking_uri
        self.client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    def get_model_version_by_alias(self, name: str, alias: str) -> Any:
        """Return the registered version that carries ``alias`` (raises if none does)."""
        return self.client.get_model_version_by_alias(name, alias)

    def download(self, source: str, dst_path: str) -> str:
        """Download a version's files (its ``source`` URI) into ``dst_path``; return their path."""
        import mlflow.artifacts  # pylint: disable=import-outside-toplevel

        return mlflow.artifacts.download_artifacts(artifact_uri=source, dst_path=dst_path,
                                                   tracking_uri=self.tracking_uri)


def download_by_alias(cfg: dict, alias: str | None, output: Path, client: Any = None) -> str:
    """Download the model version that carries ``alias`` and copy its model file to ``output``.

    Args:
        cfg: Configuration dictionary.
        alias: Alias to resolve; None reads MLFLOW_MODEL_ALIAS, then mlflow.release_alias
            (default "prod").
        output: Where to write the model file (folders are created).
        client: Registry client for tests; None connects to MLFLOW_TRACKING_URI.

    Returns:
        The concrete version, e.g. "kickstarter_success_model:v3".

    Raises:
        ValueError: Missing settings, or MLFLOW_TRACKING_URI not set.
        SystemExit: No version carries the alias, or the version has no model file (clear message).
    """
    settings = registry_settings(cfg)
    alias = (alias or os.getenv("MLFLOW_MODEL_ALIAS", "").strip()
             or str((cfg.get("mlflow") or {}).get("release_alias") or "prod"))
    uri = model_uri(settings["model_name"], alias)
    if client is None:
        server = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        if not server:
            raise ValueError("MLFLOW_TRACKING_URI is not set (.env on a laptop, the workflow env "
                             "in GitHub, the service settings on Render)")
        client = MlflowRegistry(server)
    try:
        version = client.get_model_version_by_alias(settings["model_name"], alias)
    except Exception as error:  # pylint: disable=broad-exception-caught  # MlflowException, HTTP errors
        raise SystemExit(f"No model version carries '{alias}' ({uri}). Set the alias on a gated "
                         f"version in the MLflow UI first. Details: {error}") from error
    concrete = f"{settings['model_name']}:v{version.version}"
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(client.download(version.source, tmp))
        source = local / settings["model_file"] if local.is_dir() else local
        if not source.is_file() or source.name != settings["model_file"]:
            raise SystemExit(f"{uri} ({concrete}) has no file named {settings['model_file']}")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
    return concrete
