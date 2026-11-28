"""Print new #agent-feed messages written by people (not bots or webhooks), one per line, tab-separated:
D<message id>\t<author>\t<discord link>\t<text>.
Reads DISCORD_BOT_TOKEN and DISCORD_CHANNEL_ID from the environment or from .env in the repo root. Prints nothing
(exit 0) when they are missing, so the inbox watcher keeps working without Discord.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(key: str) -> str:
    v = os.environ.get(key, "").strip()
    if v:
        return v
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return ""


OWN = set(os.environ.get("DISCORD_SKIP", "intel,lead,rc-bot,dave-lead,agent-D").split(","))


def main() -> int:
    tok, ch = _env("DISCORD_BOT_TOKEN"), _env("DISCORD_CHANNEL_ID")
    if not tok or not ch:
        return 0
    req = urllib.request.Request(f"https://discord.com/api/v10/channels/{ch}/messages?limit=20",
                                 headers={"Authorization": f"Bot {tok}", "User-Agent": "DiscordBot (local, 1.0)"})
    try:
        msgs = json.loads(urllib.request.urlopen(req, timeout=20).read())
    except Exception as exc:  # noqa: BLE001
        print(f"[discord_read] {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        return 0
    for m in msgs:
        a = m.get("author", {})
        # people, and teammates' agents posting through webhooks; our own posts and the leaderboard bot are skipped
        if a.get("username", "") in OWN or (a.get("bot") and not m.get("webhook_id")):
            continue
        parts = [m.get("content") or ""] + [f"{e.get('title') or ''}: {e.get('description') or ''}"
                                             for e in m.get("embeds", [])]
        text = " | ".join(x for x in parts if x.strip(": ")).replace("\n", " ").replace("\t", " ")[:500]
        gid = m.get("guild_id", "@me")
        print(f"D{m['id']}\t{a.get('username', '?')}\thttps://discord.com/channels/{gid}/{ch}/{m['id']}\t{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
