"""
evaluate.py  [Step 6: EVALUATE]
===============================
Purpose   Score the fitted pipeline on data it has never seen, set the shortlist cutoff and
          decide the quality gate
Input     Fitted pipeline + X_eval, y_eval (validation split; test split once, at the end)
Output    Dictionary of plain numbers, e.g. {"roc_auc": 0.74, "precision_top_share": 0.59}
Called by main.py          Feeds  the quality gate, reports/metrics.json and W&B

Why it matters
- Never score on training data: it hides overfitting
- Metric choice follows the business goal and problem type (set in config)
- The 0/1 cutoff follows the investor's capacity: the top ``shortlist_share`` of campaigns
  (10 %) are flagged, so the number of flags matches the number of calls the team can make
- The gate is a pass mark set before training: a model below it is never saved or shipped

Tests     tests/test_evaluate.py
"""
import logging
import math

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

PROBLEM_TYPES = ("classification", "regression")
GATE_DIRECTIONS = ("higher_is_better", "lower_is_better")
PROBABILITY_FLOOR = 1e-6  # keeps a cutoff strictly inside (0, 1), as infer.py requires


class QualityGateError(ValueError):
    """The model missed the quality gate: main.py stops before saving or registering it."""


def _check_inputs(X_eval: pd.DataFrame, y_eval: pd.Series,  # pylint: disable=invalid-name
                  problem_type: str, threshold: float, shortlist_share: float) -> None:
    """Raise ValueError if the problem type, the data or the settings are unusable."""
    if problem_type not in PROBLEM_TYPES:
        raise ValueError(f"problem_type must be one of {list(PROBLEM_TYPES)}, got {problem_type!r}")
    if not isinstance(X_eval, pd.DataFrame) or X_eval.empty:
        raise ValueError("X_eval must be a non-empty DataFrame")
    if len(y_eval) == 0:
        raise ValueError("y_eval is empty")
    if len(X_eval) != len(y_eval):
        raise ValueError(f"X_eval has {len(X_eval)} rows but y_eval has {len(y_eval)}")
    if not 0 < threshold < 1:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    if not 0 < shortlist_share <= 1:
        raise ValueError(f"shortlist_share must be in (0, 1], got {shortlist_share}")


def _precision_top_share(y_true: np.ndarray, proba: np.ndarray, shortlist_share: float) -> float:
    """Share of real positives among the top `shortlist_share` rows ranked by probability."""
    n_top = max(1, math.ceil(len(y_true) * shortlist_share))
    top_rows = np.argsort(-proba, kind="stable")[:n_top]
    return float(y_true[top_rows].mean())


def _classification_metrics(model: Pipeline, X_eval: pd.DataFrame,  # pylint: disable=invalid-name
                            y_true: np.ndarray, threshold: float,
                            shortlist_share: float) -> dict[str, float]:
    """ROC AUC, threshold metrics and shortlist precision for a binary classifier."""
    if not hasattr(model, "predict_proba"):
        raise TypeError("model has no predict_proba: classification metrics need probabilities")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_eval has a single class: ROC AUC needs both classes")
    proba = model.predict_proba(X_eval)[:, 1]
    predicted = (proba >= threshold).astype(int)
    precision_top = _precision_top_share(y_true, proba, shortlist_share)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision_top_share": precision_top,
        "lift_top_share": float(precision_top / y_true.mean()),
        "flagged_share": float(predicted.mean()),
    }


def _regression_metrics(model: Pipeline, X_eval: pd.DataFrame,  # pylint: disable=invalid-name
                        y_true: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and R2 for a regressor."""
    predicted = model.predict(X_eval)
    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, predicted))),
        "mae": float(mean_absolute_error(y_true, predicted)),
        "r2": float(r2_score(y_true, predicted)),
    }


# Signature fixed by the course contract: X_eval name and six arguments.
# pylint: disable-next=invalid-name,too-many-arguments
def evaluate_model(model: Pipeline, X_eval: pd.DataFrame, y_eval: pd.Series, problem_type: str, *,
                   threshold: float = 0.5, shortlist_share: float = 0.1) -> dict[str, float]:
    """Score a fitted pipeline on unseen data and return plain float metrics.

    Args:
        model: Fitted pipeline from train.train_model.
        X_eval: Features of the evaluation split (never the training split).
        y_eval: True target, same length as X_eval.
        problem_type: "classification" or "regression".
        threshold: Probability at or above which a row is predicted as 1 (classification only).
        shortlist_share: Share of rows, ranked by probability, kept in the shortlist
            (classification only).

    Returns:
        Classification: roc_auc, accuracy, precision, recall, f1, precision_top_share,
            lift_top_share (shortlist hit rate / base rate) and flagged_share (share predicted 1).
        Regression: rmse, mae, r2.

    Raises:
        ValueError: Unknown problem type, empty or mismatched data, a single class, or a threshold
            or shortlist_share out of range.
        TypeError: Classification model without predict_proba.
    """
    _check_inputs(X_eval, y_eval, problem_type, threshold, shortlist_share)
    y_true = np.asarray(y_eval)
    if problem_type == "regression":
        metrics = _regression_metrics(model, X_eval, y_true)
    else:
        metrics = _classification_metrics(model, X_eval, y_true, threshold, shortlist_share)
    logger.info("Evaluated %s rows (%s): %s", len(y_true), problem_type, metrics)
    return metrics


def shortlist_cutoff(model: Pipeline, X_eval: pd.DataFrame,  # pylint: disable=invalid-name
                     shortlist_share: float) -> float:
    """Probability cutoff that flags exactly the top ``shortlist_share`` of rows as 1.

    Args:
        model: Fitted classifier with predict_proba.
        X_eval: Validation features (never the training split, never the test split).
        shortlist_share: Share of campaigns the investor can contact, e.g. 0.10.

    Returns:
        The probability of the last row that still fits in the shortlist, kept inside (0, 1).
        Rows scored at or above it are predicted 1.

    Raises:
        ValueError: Empty X_eval or shortlist_share outside (0, 1].
        TypeError: Model without predict_proba.

    Why: the 0/1 decision is a capacity decision. An F1-optimal cutoff (0.29 in the notebook) is
    not tied to how many campaigns the team can call; this one flags as many as it can call.
    """
    if not isinstance(X_eval, pd.DataFrame) or X_eval.empty:
        raise ValueError("X_eval must be a non-empty DataFrame")
    if not 0 < shortlist_share <= 1:
        raise ValueError(f"shortlist_share must be in (0, 1], got {shortlist_share}")
    if not hasattr(model, "predict_proba"):
        raise TypeError("model has no predict_proba: a shortlist cutoff needs probabilities")
    proba = np.sort(model.predict_proba(X_eval)[:, 1])[::-1]
    n_top = max(1, math.ceil(len(proba) * shortlist_share))
    cutoff = float(np.clip(proba[n_top - 1], PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR))
    logger.info("Shortlist cutoff %.4f flags the top %.0f%% (%d of %d rows)",
                cutoff, shortlist_share * 100, n_top, len(proba))
    return cutoff


def check_quality_gate(metrics: dict[str, float], metric: str, threshold: float,
                       direction: str) -> None:
    """Stop the pipeline unless ``metrics[metric]`` passes the gate set in config.yaml.

    Args:
        metrics: Validation metrics from evaluate_model.
        metric: Gate metric, e.g. "roc_auc".
        threshold: Pass mark, e.g. 0.70.
        direction: "higher_is_better" (pass when >= threshold) or "lower_is_better" (<=).

    Raises:
        ValueError: Unknown direction, or the metric is not in ``metrics``.
        QualityGateError: The model misses the pass mark (a ValueError, so main.py exits with 1).

    Why: a weak model must never be saved, registered in W&B or shipped in a release.
    """
    if direction not in GATE_DIRECTIONS:
        raise ValueError(f"direction must be one of {list(GATE_DIRECTIONS)}, got {direction!r}")
    if metric not in metrics:
        raise ValueError(f"Gate metric {metric!r} is not among the metrics {sorted(metrics)}")
    value = metrics[metric]
    met = value >= threshold if direction == "higher_is_better" else value <= threshold
    summary = f"{metric} = {value:.3f} (threshold {threshold}, {direction})"
    if not met:
        logger.error("Quality gate NOT MET: %s. The model is not saved", summary)
        raise QualityGateError(f"Quality gate NOT MET: {summary}")
    logger.info("Quality gate MET: %s", summary)
