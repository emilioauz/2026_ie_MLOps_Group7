"""
prepare_inference.py  [DVC stage 1: build the "new campaigns" file to score]
============================================================================
Build data/inference/new_campaigns.csv from the raw Kaggle file: the campaigns that were still LIVE
when the data was collected (their outcome was unknown), inside the investor's scope (goal of at
least 10,000 USD), with every column that is only known after a campaign ends removed.

Why
- These rows look exactly like what the investor sees on launch day: real, unlabelled campaigns.
  Scoring them is the batch use case of the business case (a weekly shortlist)
- Only ONE data file lives on DagsHub (the raw CSV). This file is rebuilt from it by ``dvc repro``,
  so it can never drift from the raw data version recorded in Git
- No learning happens here and no row is changed: rows are selected and leakage columns dropped

Usage   python scripts/prepare_inference.py [--config config.yaml]   (normally run by: dvc repro)
Tests   tests/test_prepare_inference.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # "python scripts/..." puts only scripts/ on the path

from src import config, load_data, utils  # noqa: E402  pylint: disable=wrong-import-position

logger = logging.getLogger(__name__)


# pylint: disable-next=too-many-arguments
def select_new_campaigns(raw: pd.DataFrame, *, state_column: str, inference_states: list[str],
                         leakage_columns: list[str], goal_column: str,
                         min_goal: float | None = None) -> pd.DataFrame:
    """Keep the unlabelled, in-scope campaigns and drop every column known only after the end.

    Args:
        raw: Raw Kaggle data (load_data.load_raw_data).
        state_column: Column holding the campaign state, e.g. "state".
        inference_states: States whose outcome is still unknown, e.g. ["live"].
        leakage_columns: Columns only known after a campaign ends (pledged, backers, ...).
        goal_column: Raw goal column in USD, e.g. "usd_goal_real".
        min_goal: Business scope: smaller goals are dropped. None keeps every goal.

    Returns:
        The selected rows, without the state and leakage columns, with a fresh index.

    Raises:
        ValueError: A needed column is missing, inference_states is empty, or no row is selected.
    """
    missing = [column for column in (state_column, goal_column) if column not in raw.columns]
    if missing:
        raise ValueError(f"Raw data is missing column(s) {missing}")
    if not inference_states:
        raise ValueError("data.inference_states is empty: name the states to score, e.g. [live]")
    rows = raw[raw[state_column].isin(inference_states)]
    if min_goal is not None:
        rows = rows[rows[goal_column] >= min_goal]
    if rows.empty:
        raise ValueError(f"No raw row has state in {inference_states} within scope: nothing to score")
    dropped = [state_column] + [column for column in leakage_columns if column in rows.columns]
    logger.info("Selected %d new campaigns (states %s), dropped columns %s",
                len(rows), inference_states, dropped)
    return rows.drop(columns=dropped).reset_index(drop=True)


def main(argv: list[str] | None = None) -> Path:
    """Read config.yaml, select the new campaigns and write paths.inference_data.

    Args:
        argv: Command line arguments (None reads sys.argv).

    Returns:
        The path of the written CSV.
    """
    parser = argparse.ArgumentParser(description="Build the new-campaigns file to score")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    cfg = config.load_config(args.config)
    raw = load_data.load_raw_data(config.resolve_path(cfg, "raw_data", REPO_ROOT))
    new = select_new_campaigns(
        raw,
        state_column=cfg["data"]["state_column"],
        inference_states=list(cfg["data"].get("inference_states") or []),
        leakage_columns=list(cfg["cleaning"]["leakage_columns"]),
        goal_column=cfg["cleaning"]["columns"]["goal"],
        min_goal=cfg["cleaning"].get("min_investable_goal_usd"),
    )
    output = config.resolve_path(cfg, "inference_data", REPO_ROOT)
    utils.save_csv(new, output)
    return output


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f"FAILED: {error}")
