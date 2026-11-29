"""Tests for runlog.py and notifier.py against a fake Discord server on localhost. No network, no real webhook.

  env -u PYTHONPATH .venv/bin/python -m pytest -q test_runlog.py      (or: python test_runlog.py)
"""
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="rc_runs_")
os.environ["RC_RUNS_DIR"] = str(Path(TMP) / "runs")
os.environ["DISCORD_WEBHOOK_URL"] = ""  # set per test below

import notifier  # noqa: E402
import runlog  # noqa: E402

# Never read the real .env (it holds the live webhook): look for .env in an empty temp folder instead.
notifier.HERE = Path(TMP)


class FakeDiscord(BaseHTTPRequestHandler):
    received: list = []
    fail_first_with_429 = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if FakeDiscord.fail_first_with_429:
            FakeDiscord.fail_first_with_429 = False
            out = json.dumps({"retry_after": 0.1}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        FakeDiscord.received.append(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def _server():
    srv = HTTPServer(("127.0.0.1", 0), FakeDiscord)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/webhook"


def test_payload_shape():
    p = notifier.build_payload("x" * 5000, "done", "A/train r1", {"GPU-h": 1.5}, "vato")
    e = p["embeds"][0]
    assert p["allowed_mentions"] == {"parse": []}
    assert len(e["description"]) == 4000 and e["color"] == notifier.COLOR["done"]
    assert e["title"].startswith("✅ DONE") and e["fields"][0] == {"name": "GPU-h", "value": "1.5", "inline": True}


def test_notify_sends_and_retries_429():
    srv, url = _server()
    FakeDiscord.received.clear()
    FakeDiscord.fail_first_with_429 = True
    assert notifier.notify("hello", status="failed", title="t", url=url) is True
    assert len(FakeDiscord.received) == 1
    assert FakeDiscord.received[0]["embeds"][0]["description"] == "hello"
    srv.shutdown()


def test_notify_never_raises():
    assert notifier.notify("no webhook configured") is False                     # nothing set
    os.environ["DISCORD_WEBHOOK_URL"] = "https://example.com/not-discord"
    assert notifier.notify("refuses non-discord url") is False
    os.environ["DISCORD_WEBHOOK_URL"] = ""
    assert notifier.notify("dead server", url="http://127.0.0.1:9/x", timeout=0.5) is False
    feed = (Path(os.environ["RC_RUNS_DIR"]) / "feed.log").read_text()
    assert "no webhook configured" in feed and "dead server" in feed


def test_metric_and_wilson():
    m = runlog.parse_metric("47/50")
    assert m["k"] == 47 and m["rate"] == 0.94 and m["wilson95"][0] < 0.94 < m["wilson95"][1]
    assert runlog.parse_metric("3.5") == 3.5 and runlog.parse_metric("abc") == "abc"
    lo, hi = runlog.wilson(87, 100)
    assert abs(lo - 0.790) < 0.002 and abs(hi - 0.922) < 0.002  # matches the LIBERO table


def test_run_lifecycle_and_table():
    srv, url = _server()
    FakeDiscord.received.clear()
    orig = notifier.webhook_url
    runlog.notify.__globals__["webhook_url"] = lambda: None
    try:
        # route posts to the fake server
        real_notify = runlog.notify
        runlog.notify = lambda *a, **k: real_notify(*a, **{**k, "url": url})
        rec = runlog.start("A", "train", "vato", "pi0.5 full FT test", device="H100", config={"steps": "300"})
        runlog.update(rec.run_id, metrics={"success": "9/10"}, note="mid-run")
        runlog.close(rec.run_id, "done", "test finished", gpu_hours=0.2, cost_usd=0.8)
        r = runlog.RunRecord.load(rec.run_id)
        assert r.status == "done" and r.metrics["success"]["k"] == 9 and r.cost_usd == 0.8 and r.ended
        assert len(r.notes) == 1 and r.git.get("commit") is not None
        assert [b["embeds"][0]["title"].split()[1] for b in FakeDiscord.received] == ["STARTED", "DONE"]
        with runlog.Run(track="B", kind="datagen", owner="p2", what="ctx manager fails") as run:
            run.metric(demos="100")
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                pass
        failed_id = None
        try:
            with runlog.Run(track="B", kind="datagen", owner="p2", what="really fails") as run:
                failed_id = run.run_id
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert runlog.RunRecord.load(failed_id).status == "failed"
        t = runlog.table()
        assert "pi0.5 full FT test" in t and "Total GPU-hours 0.20" in t and "success 9/10 (90 %" in t
        assert (Path(os.environ["RC_RUNS_DIR"]).parent / "RUNS.md").exists()
    finally:
        runlog.notify = real_notify
        runlog.notify.__globals__["webhook_url"] = orig
        srv.shutdown()


def test_validation_and_forward_compat():
    try:
        runlog.start("Z", "train", "x", "bad track", post=False)
        raise AssertionError("bad track accepted")
    except ValueError:
        pass
    rec = runlog.start("D", "eval", "p4", "newer writer", post=False)
    raw = json.loads(rec.path.read_text())
    raw["some_future_field"] = 1
    rec.path.write_text(json.dumps(raw))
    r = runlog.RunRecord.load(rec.run_id)
    assert r.extra["some_future_field"] == 1


def test_cli():
    rid = None
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runlog.main(["start", "--track", "C", "--kind", "eval", "--owner", "p3", "--what", "cli run", "--quiet",
                     "--config", "episodes=50"])
    rid = buf.getvalue().strip().splitlines()[-1]
    with contextlib.redirect_stdout(io.StringIO()):
        runlog.main(["finish", rid, "--metric", "success=40/50", "--gpu-hours", "0.1", "--cost", "0.4"])
    r = runlog.RunRecord.load(rid)
    assert r.status == "done" and r.config == {"episodes": "50"} and r.metrics["success"]["n"] == 50


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
