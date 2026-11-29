"""Sum Claude Code token usage for a project from the local transcripts and price it at list rates.

  python3 tools/claude_usage.py                     # project folders whose name contains "reality-check"
  python3 tools/claude_usage.py --match rc- --match reality-check --since 2026-11-27

Reads ~/.claude/projects/<folder>/**/*.jsonl (main sessions and their subagents), counts each API call once
(message id + request id), and prints tokens and dollars per model. The dollar figure is tokens times the list
prices below; it is not a billing statement (a subscription plan is not billed per token).
Prices in dollars per million tokens: input, output, cache read. Cache writes cost 1.25 x input for the
5-minute cache and 2 x input for the 1-hour cache. Update PRICES when prices change.
"""
import argparse
import collections
import json
import os

PRICES = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", action="append", help="substring of the project folder name (repeatable)")
    ap.add_argument("--since", default="", help="count calls from this UTC date on, YYYY-MM-DD")
    ap.add_argument("--until", default="9999", help="count calls before this UTC date, YYYY-MM-DD")
    a = ap.parse_args()
    match = a.match or ["reality-check"]
    root = os.path.expanduser("~/.claude/projects")
    files = []
    for d in sorted(os.listdir(root)):
        if any(m in d for m in match):
            for dp, _dirs, fs in os.walk(os.path.join(root, d)):
                files += [os.path.join(dp, f) for f in fs if f.endswith(".jsonl")]
    seen = set()
    by = collections.defaultdict(collections.Counter)
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                if '"usage"' not in line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                m = o.get("message") or {}
                u = m.get("usage")
                if not u or not m.get("model"):
                    continue
                ts = (o.get("timestamp") or "")[:10]
                if ts and not (a.since <= ts < a.until):
                    continue
                key = (m.get("id"), o.get("requestId"))
                if key in seen:
                    continue
                seen.add(key)
                c = by[m["model"]]
                w = u.get("cache_creation_input_tokens", 0)
                w1h = (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0)
                c["calls"] += 1
                c["in"] += u.get("input_tokens", 0)
                c["out"] += u.get("output_tokens", 0)
                c["read"] += u.get("cache_read_input_tokens", 0)
                c["w1h"] += w1h
                c["w5m"] += w - w1h
    print(f"{len(files)} transcript files, {len(seen)} calls")
    print(f"{'model':20} {'calls':>7} {'input':>10} {'write 5m':>12} {'write 1h':>12} {'cache read':>15} {'output':>11} {'dollars':>9}")
    total = 0.0
    for model, c in sorted(by.items(), key=lambda kv: -kv[1]["out"]):
        price = PRICES.get(model)
        cost = None
        if price:
            pi, po, pr = price
            cost = (c["in"] * pi + c["w5m"] * pi * 1.25 + c["w1h"] * pi * 2 + c["read"] * pr + c["out"] * po) / 1e6
            total += cost
        shown = f"{cost:9.2f}" if cost is not None else "  no price"
        print(f"{model:20} {c['calls']:7} {c['in']:10,} {c['w5m']:12,} {c['w1h']:12,} {c['read']:15,} {c['out']:11,} {shown}")
    print(f"TOTAL at list prices: ${total:,.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
