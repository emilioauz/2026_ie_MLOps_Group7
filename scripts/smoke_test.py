"""
smoke_test.py  [Is the running API alive and answering correctly?]
==================================================================
Checks a running API (local, Docker or Render):
1. GET /health returns 200 (model loaded); optionally on the expected Git commit (proves the NEW
   release is live) and the expected model version (proves the image carries the promoted model)
2. POST /predict with scripts/sample_request.json returns 200, one prediction per campaign, and
   probabilities between 0 and 1

Usage
    python scripts/smoke_test.py --url http://127.0.0.1:8000
    python scripts/smoke_test.py --url https://<service>.onrender.com --expect-commit <sha> \
        --expect-model-version kickstarter_success_model:v3 --timeout 1200

Python standard library only, so it runs anywhere (GitHub runners, a laptop) without installing anything.
Exit code 0 = passed; any failure exits with a message (and code 1).
Tests   tests/test_smoke_test.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SAMPLE_REQUEST = Path(__file__).resolve().parent / "sample_request.json"


def http_json(url: str, payload: dict | None = None, timeout: int = 60) -> tuple[int, Any]:
    """Send a GET (or a POST when payload is given) and return (status, parsed body).

    Args:
        url: Full URL.
        payload: JSON body for a POST; None sends a GET.
        timeout: Seconds before giving up on this one request.

    Returns:
        ``(status_code, body)``; status 0 when the server could not be reached. Never raises.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310: our own URL
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as error:
        return 0, str(error)


def wait_until_healthy(base_url: str, expect_commit: str, timeout_s: int, interval_s: int) -> dict:
    """Poll /health until it is 200 on the expected commit, or stop after timeout_s.

    Args:
        base_url: Service address without a trailing slash.
        expect_commit: Commit /health must report; empty accepts any.
        timeout_s: Total seconds to wait (free Render services sleep and wake up slowly).
        interval_s: Seconds between two checks.

    Returns:
        The /health body.
    """
    deadline = time.time() + timeout_s
    while True:
        status, body = http_json(f"{base_url}/health")
        commit = body.get("git_commit", "") if isinstance(body, dict) else ""
        print(f"/health -> {status} | git_commit={commit or '?'}", flush=True)
        if status == 200 and (not expect_commit or commit == expect_commit):
            return body
        if time.time() > deadline:
            sys.exit(f"FAILED: not healthy on the expected commit after {timeout_s}s. Last: {body}")
        time.sleep(interval_s)


def check_predictions(base_url: str, payload: dict) -> list:
    """POST the sample campaigns and check the answer's shape and values.

    Args:
        base_url: Service address.
        payload: Request body (scripts/sample_request.json).

    Returns:
        The list of predictions.
    """
    status, body = http_json(f"{base_url}/predict", payload)
    if status != 200:
        sys.exit(f"FAILED: /predict returned {status}: {body}")
    predictions = body.get("predictions", [])
    if len(predictions) != len(payload["records"]):
        sys.exit(f"FAILED: expected {len(payload['records'])} predictions, got {len(predictions)}")
    if not all(0 <= item["probability"] <= 1 for item in predictions):
        sys.exit(f"FAILED: probabilities outside [0, 1]: {predictions}")
    return predictions


def main(argv: list[str] | None = None) -> None:
    """Run the smoke test against ``--url``.

    Args:
        argv: Command line arguments (None reads sys.argv).
    """
    parser = argparse.ArgumentParser(description="Smoke test the prediction API")
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--expect-commit", default="", help="Git SHA /health must report")
    parser.add_argument("--expect-model-version", default="", help="model_version /health must report")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds to wait for a healthy service")
    parser.add_argument("--interval", type=int, default=15, help="Seconds between /health checks")
    args = parser.parse_args(argv)
    base_url = args.url.rstrip("/")

    health = wait_until_healthy(base_url, args.expect_commit, args.timeout, args.interval)
    print(f"Healthy | model_version={health.get('model_version')} | git_commit={health.get('git_commit')}")
    if args.expect_model_version and health.get("model_version") != args.expect_model_version:
        sys.exit(f"FAILED: expected model_version {args.expect_model_version}, "
                 f"got {health.get('model_version')}")
    predictions = check_predictions(base_url, json.loads(SAMPLE_REQUEST.read_text(encoding="utf-8")))
    print(f"/predict -> 200 | {predictions}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
