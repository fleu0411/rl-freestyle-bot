"""End-to-end smoke test & local dashboard HTTP test."""
from __future__ import annotations

import json
import urllib.request

from src.config import load_config
from src.dashboard import start_dashboard_server
from train import run_smoke_test


def test_smoke_train():
    cfg = load_config()
    run_smoke_test(cfg, "config.yaml")


def test_dashboard_serves_html_and_stats(tmp_path):
    (tmp_path / "training_stats.json").write_text(
        json.dumps({"status": "running", "cumulative_timesteps": 12345, "sps": 9999}),
        encoding="utf-8",
    )
    server = start_dashboard_server(tmp_path, host="127.0.0.1", port=0, open_browser=False)
    assert server is not None
    port = server.server_address[1]
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "RL Freestyle Bot" in html
        api = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats").read().decode("utf-8"))
        assert api["stats"]["cumulative_timesteps"] == 12345
    finally:
        server.shutdown()
        server.server_close()
