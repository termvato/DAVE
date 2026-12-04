"""Post short team updates to the Discord channel (#agent-feed) through a webhook. Standard library only.

Never raises and never blocks for long: a training run must not die because Discord is down. Every message is also
printed and appended to runs/feed.log (local, not committed), so nothing is lost without a webhook.

The webhook URL is read from the environment variable DISCORD_WEBHOOK_URL, or from the line
DISCORD_WEBHOOK_URL=... in the .env file next to this script. Vato creates the webhook and pastes the URL into
.env himself; .env is git-ignored. Anyone with the URL can post to the channel, so never commit or share it.

  python notifier.py --test                              # sends one test message
  python notifier.py "Overnight pi0.5 run started" --status started --title "A/train"
In code:
  from notifier import notify
  notify("pi0.5 r1 reached 47/50 at step 8k", status="done", title="A/train pi05_r1", fields={"GPU-h": 6.1})
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUSES = ("info", "started", "running", "done", "failed", "needs_approval", "submitted")
BADGE = {"info": "ℹ️", "started": "🚀", "running": "⏳", "done": "✅", "failed": "❌", "needs_approval": "✋",
         "submitted": "📤"}
COLOR = {"info": 0x95A5A6, "started": 0x3498DB, "running": 0x3498DB, "done": 0x2ECC71, "failed": 0xE74C3C,
         "needs_approval": 0xF1C40F, "submitted": 0x9B59B6}
_DISCORD_PREFIXES = ("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/",
                     "https://ptb.discord.com/api/webhooks/", "https://canary.discord.com/api/webhooks/")


def webhook_url() -> str | None:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        env = HERE / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                line = line.strip()
                if line.startswith("DISCORD_WEBHOOK_URL="):
                    url = line.split("=", 1)[1].strip().strip('"').strip("'")
    return url or None


def _feed_dir() -> Path:
    return Path(os.environ.get("RC_RUNS_DIR", HERE / "runs"))


def build_payload(summary: str, status: str, title: str | None, fields: dict | None, who: str | None) -> dict:
    """Discord webhook JSON: one embed with a coloured status badge. No @mentions are ever parsed."""
    embed = {
        "title": f"{BADGE.get(status, '')} {status.upper()}" + (f" · {title}" if title else ""),
        "description": summary[:4000],
        "color": COLOR.get(status, COLOR["info"]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if fields:
        embed["fields"] = [{"name": str(k)[:256], "value": str(v)[:1024] or "-", "inline": True}
                           for k, v in list(fields.items())[:25]]
    embed["title"] = embed["title"][:256]
    return {"username": (who or "rc-bot")[:80], "embeds": [embed], "allowed_mentions": {"parse": []}}


def notify(summary: str, status: str = "info", title: str | None = None, fields: dict | None = None,
           who: str | None = None, url: str | None = None, timeout: float = 5.0) -> bool:
    """Send one update. Returns True if Discord accepted it, False otherwise (never raises).

    `url` is for tests; normally it comes from DISCORD_WEBHOOK_URL / .env and must be a Discord webhook URL.
    """
    try:
        if status not in STATUSES:
            status = "info"
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} [{status}] {title + ': ' if title else ''}{summary}"
        if fields:
            line += "  " + " | ".join(f"{k}={v}" for k, v in fields.items())
        print("[notify]", line, flush=True)
        try:
            d = _feed_dir()
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "feed.log", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        if url is None:
            url = webhook_url()
            if not url:
                return False
            if not url.startswith(_DISCORD_PREFIXES):
                print("[notify] DISCORD_WEBHOOK_URL is not a Discord webhook URL; not sending", flush=True)
                return False
        data = json.dumps(build_payload(summary, status, title, fields, who)).encode()
        for _ in range(3):
            req = urllib.request.Request(url, data=data, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "rc-notifier/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return 200 <= r.status < 300
            except urllib.error.HTTPError as e:
                if e.code == 429:  # rate limited: Discord says how long to wait
                    try:
                        wait = float(json.loads(e.read() or b"{}").get("retry_after", 1.0))
                    except (ValueError, AttributeError):
                        wait = 1.0
                    time.sleep(min(max(wait, 0.1), 5.0))
                    continue
                print(f"[notify] Discord answered HTTP {e.code}; message kept in feed.log", flush=True)
                return False
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                print(f"[notify] could not reach Discord ({e!r}); message kept in feed.log", flush=True)
                return False
        return False
    except Exception as e:  # last line of defence: never break the caller
        print(f"[notify] internal error {e!r}", flush=True)
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", nargs="?", default=None)
    ap.add_argument("--status", default="info", choices=STATUSES)
    ap.add_argument("--title", default=None)
    ap.add_argument("--who", default=None, help="name shown as the sender (default rc-bot)")
    ap.add_argument("--test", action="store_true", help="send a test message")
    a = ap.parse_args()
    if a.test:
        if not webhook_url():
            raise SystemExit("No DISCORD_WEBHOOK_URL in the environment or in .env; see docs/team/TEAM.md 'Discord setup'.")
        ok = notify("Test from the Reality Check notifier. If you can read this, the webhook works.",
                    status="info", title="setup check")
        raise SystemExit(0 if ok else "Sending failed; see the message above.")
    if not a.summary:
        ap.error("give a summary or --test")
    if not webhook_url():
        print("[notify] no DISCORD_WEBHOOK_URL in the environment or in .env next to notifier.py; "
              "message kept in feed.log only (see docs/team/SETUP_DISCORD.md)", flush=True)
    raise SystemExit(0 if notify(a.summary, a.status, a.title, who=a.who) else 1)
