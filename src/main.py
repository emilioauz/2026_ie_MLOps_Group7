"""
main.py  [Step 0: ORCHESTRATOR]
================================
Run the whole pipeline, in order, with one command: python -m src.main (dvc repro runs the same)

    load -> clean -> validate -> split -> features -> train -> shortlist cutoff -> evaluate
    -> QUALITY GATE -> test audit -> save -> register -> infer

Every value comes from config.yaml, every secret from .env (or the CI/Render environment).
main.py only calls the other modules and passes data between them; cleaning, feature, model,
evaluation and tracking logic live in their own modules.

Why the order matters
- The quality gate sits BEFORE save_model: a model that misses the gate is never saved,
  never registered in MLflow and so can never be released (the run exits with code 1)
- The test split is used once, after the gate, as a report only: decisions use validation
- Tracking is optional (src/tracking.py): without MLFLOW_TRACKING_URI the pipeline runs the same

Outputs (paths in config.yaml)
    paths.clean_data    cleaned training data
    paths.metrics       validation (and test) metrics, the cutoff and the gate result
    paths.model         fitted pipeline with its shortlist cutoff (only when the gate is met)
    paths.predictions   scores for paths.inference_data (test split if that file is absent)
    paths.log_file      run log (console + file)

Tests     tests/test_main.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from src import (
    clean_data,
    config,
    evaluate,
    features,
    infer,
    load_data,
    logger as log_setup,
    tracking,
    train,
    utils,
    validate,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Signature fixed by the course contract.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def split_data(
    X: pd.DataFrame,  # pylint: disable=invalid-name
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
    stratify: bool,
) -> tuple:
    """Split into train, validation and test sets; both sizes are shares of the FULL data.

    Returns:
        ``(X_train, X_val, X_test, y_train, y_val, y_test)``

    Raises:
        ValueError: If a size is not between 0 and 1, or test_size + val_size >= 1.
    """
    if not 0 < test_size < 1 or not 0 < val_size < 1 or test_size + val_size >= 1:
        raise ValueError(
            f"Bad split sizes: test_size={test_size}, val_size={val_size}; "
            "each must be in (0, 1) and together below 1"
        )
    X_rest, X_test, y_rest, y_test = train_test_split(  # pylint: disable=invalid-name
        X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None
    )
    val_share = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(  # pylint: disable=invalid-name
        X_rest,
        y_rest,
        test_size=val_share,
        random_state=random_state,
        stratify=y_rest if stratify else None,
    )
    logger.info(
        "Split: %d train, %d validation, %d test rows", len(X_train), len(X_val), len(X_test)
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _path(cfg: dict, key: str) -> Path:
    """Resolve ``paths.<key>`` against the project root (absolute paths are kept)."""
    return config.resolve_path(cfg, key, PROJECT_ROOT)


def _validate(df: pd.DataFrame, cfg: dict, target: str | None) -> None:
    """Run validate_dataframe with the shared data contract from config.yaml."""
    required, rules = config.validation_rules(cfg)
    validate.validate_dataframe(df, required, target, **rules)


def _load_clean_data(cfg: dict, run: Any) -> pd.DataFrame:
    """Load, clean and validate the training data, and save the clean copy."""
    target = cfg["data"]["target_column"]
    raw = load_data.load_raw_data(_path(cfg, "raw_data"))
    clean = clean_data.clean_dataframe(raw, target, **config.cleaning_rules(cfg, training=True))
    _validate(clean, cfg, target)
    utils.save_csv(clean, _path(cfg, "clean_data"))
    tracking.log_metrics(run, {"raw_rows": len(raw), "clean_rows": len(clean),
                               "positive_rate": float(clean[target].mean())}, prefix="data/")
    return clean


def _train(cfg: dict, columns: list[str], train_set: tuple) -> Any:
    """Fit the feature recipe + model on the training split only."""
    feat_cfg, model_cfg = cfg["features"], cfg["model"]
    preprocessor = features.get_feature_preprocessor(
        feat_cfg["numeric"],
        feat_cfg["categorical"],
        feat_cfg["log"],
        feat_cfg["rare_category_minimum"],
    )
    return train.train_model(
        train_set[0][columns],
        train_set[1],
        preprocessor,
        cfg["data"]["problem_type"],
        {"type": model_cfg["type"], "params": model_cfg["params"]},
        model_cfg["random_state"],
    )


def _evaluate(cfg: dict, model: Any, X_eval: pd.DataFrame,  # pylint: disable=invalid-name
              y_eval: pd.Series, cutoff: float) -> dict[str, float]:
    """Score one split with the shortlist cutoff that will ship with the model."""
    return evaluate.evaluate_model(
        model, X_eval, y_eval, cfg["data"]["problem_type"],
        threshold=cutoff, shortlist_share=cfg["evaluation"]["shortlist_share"],
    )


def _save_metrics(report: dict[str, Any], path: Path) -> None:
    """Write the metrics report (validation, test, cutoff, gate) as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _gate(cfg: dict, val_metrics: dict[str, float], report: dict[str, Any], run: Any) -> None:
    """Record the gate result, then stop the run (QualityGateError) if the gate is not met.

    The metrics file is written first in both cases, so a failed run still shows WHY it failed.
    """
    gate = cfg["evaluation"]
    value = val_metrics[gate["metric"]]
    met = value >= gate["threshold"] if gate["direction"] == "higher_is_better" else value <= gate["threshold"]
    report["gate"] = {"metric": gate["metric"], "threshold": gate["threshold"],
                      "direction": gate["direction"], "value": value, "met": met}
    report["gate_met"] = met
    _save_metrics(report, _path(cfg, "metrics"))
    tracking.log_metrics(run, {"gate_met": float(met)}, prefix="gate/")
    evaluate.check_quality_gate(val_metrics, gate["metric"], gate["threshold"], gate["direction"])


def _audit_on_test(cfg: dict, model: Any, test_set: tuple, columns: list[str], cutoff: float,
                   report: dict[str, Any], run: Any) -> None:
    """Report the test metrics once (evaluation.evaluate_on_test), never used for a decision."""
    if not cfg["evaluation"].get("evaluate_on_test", False):
        return
    test_metrics = _evaluate(cfg, model, test_set[0][columns], test_set[1], cutoff)
    logger.info("Test audit (report only, never tune on it): %s", test_metrics)
    report["test"] = test_metrics
    tracking.log_metrics(run, test_metrics, prefix="test/")


def _register(cfg: dict, report: dict[str, Any], run: Any) -> str | None:
    """Log the saved, gated model to MLflow and register it as a new model version."""
    lineage = tracking.run_lineage(cfg, PROJECT_ROOT)
    return tracking.log_file_artifact(
        run,
        name=str(tracking.setting(cfg, "registered_model_name", "model")),
        artifact_type="model",
        file_path=_path(cfg, "model"),
        description=f"Gated pipeline: {report['gate']['metric']} {report['gate']['value']:.3f} on validation",
        metadata={"cutoff": report["cutoff"], "validation": report["validation"],
                  "gate": report["gate"], **lineage},
    )


def _predict(cfg: dict, model: Any, columns: list[str], fallback: pd.DataFrame) -> pd.DataFrame:
    """Score paths.inference_data if it exists, otherwise the held-out test rows.

    The cutoff is read from the model itself, exactly as the API does.
    """
    id_column = cfg["data"]["id_column"]
    source = _path(cfg, "inference_data")
    if source.exists():
        new = clean_data.clean_dataframe(
            load_data.load_raw_data(source), None, **config.cleaning_rules(cfg, training=False)
        )
        _validate(new, cfg, None)
    else:
        logger.warning("No inference file at %s: scoring the test split instead", source)
        new = fallback
    scores = infer.run_inference(
        model, new[columns], include_proba=True, threshold=infer.model_threshold(model)
    )
    return pd.concat([new[[id_column]], scores], axis=1)


def _log_predictions(cfg: dict, predictions: pd.DataFrame, run: Any) -> None:
    """Save the predictions CSV and show a preview and the file on the MLflow run."""
    path = _path(cfg, "predictions")
    utils.save_csv(predictions, path)
    rows = int(tracking.setting(cfg, "predictions_table_rows", 200))
    tracking.log_table(run, "tables/predictions_preview", predictions.head(rows))
    tracking.log_file_artifact(run, name="predictions", artifact_type="predictions", file_path=path,
                               description="Batch inference output")


def run_pipeline(cfg: dict, run: Any = None) -> dict[str, Any]:
    """Run every step once and write every output.

    Args:
        cfg: Checked configuration from config.load_config.
        run: Open MLflow run, or None when tracking is off.

    Returns:
        The metrics report: validation (and test) metrics, cutoff, gate and registered version.

    Raises:
        evaluate.QualityGateError: The gate is not met; nothing is saved or registered.
    """
    target = cfg["data"]["target_column"]
    columns = config.feature_columns(cfg)
    clean = _load_clean_data(cfg, run)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(  # pylint: disable=invalid-name
        clean[columns + [cfg["data"]["id_column"]]], clean[target], **cfg["split"]
    )
    model = _train(cfg, columns, (X_train, y_train))
    cutoff = evaluate.shortlist_cutoff(model, X_val[columns], cfg["evaluation"]["shortlist_share"])
    val_metrics = _evaluate(cfg, model, X_val[columns], y_val, cutoff)
    tracking.log_metrics(run, {**val_metrics, "cutoff": cutoff}, prefix="val/")
    tracking.log_validation_plots(run, y_val, model.predict_proba(X_val[columns]),
                                  tracking.setting(cfg, "class_names"))
    report: dict[str, Any] = {"validation": val_metrics, "cutoff": cutoff}

    _gate(cfg, val_metrics, report, run)  # stops here, before saving, if the gate is not met
    _audit_on_test(cfg, model, (X_test, y_test), columns, cutoff, report, run)
    infer.attach_threshold(model, cutoff)
    utils.save_model(model, _path(cfg, "model"))
    report["registered_version"] = _register(cfg, report, run)
    _save_metrics(report, _path(cfg, "metrics"))
    _log_predictions(cfg, _predict(cfg, model, columns, X_test), run)
    logger.info("Pipeline finished | model=%s | registered=%s", _path(cfg, "model"),
                report["registered_version"] or "tracking off")
    return report


def main(config_path: Path | None = None) -> None:
    """Entry point: read .env and config, run the pipeline; on any failure log it and exit 1.

    A failed quality gate also exits 1, so CI (dvc repro) turns red and no release can ship it.
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    run = None
    try:
        cfg = config.load_config(config_path or PROJECT_ROOT / "config.yaml")
        log_setup.configure_logging(cfg["logging"]["level"], _path(cfg, "log_file"))
        run = tracking.start_run(cfg, PROJECT_ROOT)
        run_pipeline(cfg, run)
    except (ValueError, TypeError, KeyError, OSError) as error:
        logger.error("Pipeline stopped: %s", error)
        tracking.finish_run(run, exit_code=1)
        raise SystemExit(1) from None
    tracking.finish_run(run)


if __name__ == "__main__":
    main()
