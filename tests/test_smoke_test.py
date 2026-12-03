"""Tests for scripts/smoke_test.py against a tiny local HTTP server that imitates the API."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_test.py"


def _load_script():
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("smoke_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = _load_script()


def _server(health_status=200, commit="abc", predictions=None):
    """Start a fake API on a free port; returns (base_url, server)."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body):
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # pylint: disable=invalid-name
            self._send(health_status, {"git_commit": commit, "model_version": "m:v1"})

        def do_POST(self):  # pylint: disable=invalid-name
            length = int(self.headers["Content-Length"])
            records = json.loads(self.rfile.read(length))["records"]
            items = predictions if predictions is not None else [
                {"ID": r["ID"], "probability": 0.5, "shortlisted": False} for r in records]
            self._send(200, {"predictions": items})

        def log_message(self, *args):  # keep test output quiet
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}", server


@pytest.fixture
def fake_api():
    """Factory: start a fake API with the given behaviour; every server is stopped afterwards."""
    servers = []

    def _start(**kwargs):
        url, server = _server(**kwargs)
        servers.append(server)
        return url

    yield _start
    for server in servers:
        server.shutdown()


def test_unit_http_json_unreachable_returns_status_0():
    status, body = smoke.http_json("http://127.0.0.1:9/health", timeout=1)
    assert status == 0 and body


def test_integration_healthy_api_passes(fake_api, capsys):
    smoke.main(["--url", fake_api(), "--expect-commit", "abc", "--expect-model-version", "m:v1"])
    assert "SMOKE TEST PASSED" in capsys.readouterr().out


def test_integration_wrong_commit_times_out(fake_api):
    with pytest.raises(SystemExit, match="expected commit"):
        smoke.main(["--url", fake_api(commit="old"), "--expect-commit", "new", "--timeout", "0",
                    "--interval", "0"])


def test_integration_unhealthy_api_fails(fake_api):
    with pytest.raises(SystemExit, match="not healthy"):
        smoke.main(["--url", fake_api(health_status=503), "--timeout", "0", "--interval", "0"])


def test_integration_wrong_model_version_fails(fake_api):
    with pytest.raises(SystemExit, match="expected model_version"):
        smoke.main(["--url", fake_api(), "--expect-model-version", "m:v2"])


@pytest.mark.parametrize("predictions, message", [
    ([], "expected 3 predictions"),
    ([{"probability": 1.5}] * 3, "outside"),
])
def test_integration_bad_predictions_fail(fake_api, predictions, message):
    with pytest.raises(SystemExit, match=message):
        smoke.main(["--url", fake_api(predictions=predictions)])
