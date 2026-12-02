"""
fetch_prod_model.py  [Release step: download the model a person promoted]
=========================================================================
Resolve the MLflow alias ``prod`` (models:/kickstarter_success_model@prod) to a concrete registered
version and download it to paths.model, so the release workflow (deploy.yml) can bake THAT version
into the Docker image.

Usage
    python scripts/fetch_prod_model.py                       (alias mlflow.release_alias = prod, output paths.model)
    python scripts/fetch_prod_model.py --alias staging --output /tmp/model.joblib

Needs   MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD (DagsHub user and
        token) in the environment (.env on a laptop; in GitHub the variable DAGSHUB_USER and the
        secret DAGSHUB_TOKEN)
Prints  MODEL_VERSION=<name>:<version>, also appended to $GITHUB_OUTPUT inside GitHub Actions
Read only: it never moves or tags anything in MLflow. src/registry.py does the work, shared with
the API, so both resolve the alias the same way

Tests   tests/test_fetch_prod_model.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_github_output(version: str, github_output: str | None) -> None:
    """Append ``MODEL_VERSION=<version>`` to the GitHub Actions output file, when there is one.

    Args:
        version: Concrete model version, e.g. "kickstarter_success_model:v3".
        github_output: Path from $GITHUB_OUTPUT; None outside GitHub Actions (then nothing happens).
    """
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"MODEL_VERSION={version}\n")


def main(argv: list[str] | None = None, client: Any = None) -> str:
    """Download the model version carrying ``--alias`` and report its concrete version.

    Args:
        argv: Command line arguments (None reads sys.argv).
        client: Registry client for tests; None lets src/registry.py connect to MLFLOW_TRACKING_URI.

    Returns:
        The concrete model version.
    """
    parser = argparse.ArgumentParser(description="Download the model version that carries an alias")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--alias", default=None, help="default: mlflow.release_alias (prod)")
    parser.add_argument("--output", type=Path, default=None, help="default: paths.model")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv  # pylint: disable=import-outside-toplevel
    except ImportError:  # the release job installs only mlflow-skinny and supplies the environment itself
        pass
    else:
        load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    output = args.output or REPO_ROOT / str((cfg.get("paths") or {}).get("model") or "")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))  # "python scripts/..." puts only scripts/ on the path
    from src import registry  # pylint: disable=import-outside-toplevel

    version = registry.download_by_alias(cfg, args.alias, output, client=client)
    print(f"Resolved alias {args.alias or 'from config'} -> {version} | saved to {output}")
    print(f"MODEL_VERSION={version}")
    write_github_output(version, os.getenv("GITHUB_OUTPUT"))
    return version


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(f"FAILED: {error}")
