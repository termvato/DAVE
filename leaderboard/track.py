"""Append a leaderboard snapshot and redraw the score-over-time plot.

Usage (no argument = redraw only): uv run --with matplotlib --with requests python leaderboard/track.py '<json array from /rc/leaderboard>'
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import requests

HERE = Path(__file__).parent
HISTORY = HERE / "history.jsonl"
BACKFILL = HERE / "dave_backfill.json"
PLOT = HERE / "scores_over_time.png"
WEBHOOK = HERE / ".webhook"  # Discord webhook URL for the team's #agents channel


def append(rows: list[dict]) -> None:
    snap = {"t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": rows}
    with HISTORY.open("a") as f:
        f.write(json.dumps(snap) + "\n")


SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#c4c4c4"
COLORS = HERE / "colors.json"  # team -> slot, so a team keeps its color while it stays highlighted


def team_colors(latest: dict[str, float]) -> dict[str, str]:
    """Color DAVE plus the current top teams (8 in all); a team that leaves frees its slot for a newcomer."""
    others = [t for t in sorted(latest, key=lambda k: -latest[k]) if t != "DAVE"]
    keep = {"DAVE", *others[: len(SLOTS) - 1]}
    old: dict[str, int] = json.loads(COLORS.read_text()) if COLORS.exists() else {}
    slots = {t: i for t, i in old.items() if t in keep}
    slots.setdefault("DAVE", 0)
    free = [i for i in range(len(SLOTS)) if i not in slots.values()]
    for team in sorted(keep - slots.keys(), key=lambda k: -latest[k]):
        slots[team] = free.pop(0)
    COLORS.write_text(json.dumps(slots, indent=1))
    return {t: SLOTS[i] for t, i in slots.items()}


def plot() -> None:
    snaps = [json.loads(line) for line in HISTORY.read_text().splitlines()]
    series: dict[str, list[tuple[datetime, float]]] = {}
    for s in snaps:
        t = datetime.fromisoformat(s["t"])
        for r in s["rows"]:
            series.setdefault(r["team_name"], []).append((t, r["score"]))
    backfill = [(datetime.fromisoformat(p["t"]), p["score"]) for p in json.loads(BACKFILL.read_text())]
    series["DAVE"] = backfill + series["DAVE"]
    latest = {r["team_name"]: r["score"] for r in snaps[-1]["rows"]}
    colors = team_colors(latest)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c4c4c4", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(13, 7))
    others = [t for t in series if t not in colors]
    for i, team in enumerate(others):
        xs, ys = zip(*series[team])
        ax.plot(xs, ys, color=OTHER, lw=1, marker="o", ms=3, zorder=1,
                label="Other teams" if i == 0 else None)
    labels = []
    for team in sorted(colors, key=lambda k: -latest.get(k, 0)):
        if team not in series:
            continue
        xs, ys = zip(*series[team])
        c = colors[team]
        lw = 3 if team == "DAVE" else 2
        ax.plot(xs, ys, color=c, lw=lw, marker="o", ms=5, mec="white", mew=1.2, zorder=3 if team == "DAVE" else 2,
                label=f"{team}  {latest.get(team, 0):.2f}")
        labels.append([ys[-1], ys[-1], f"{team} {ys[-1]:.2f}", xs[-1]])
    if len(backfill):
        bx, by = zip(*backfill)
        ax.plot(bx, by, ls="none", marker="o", ms=5, mfc="white", mec=colors["DAVE"], mew=1.5, zorder=4,
                label="DAVE runs before tracking (times approximate)")
    # direct labels at line ends, nudged apart so they do not collide
    labels.sort(key=lambda l: -l[0])  # stack downward from the top score, which stays on its line
    gap = 2.2
    for i in range(1, len(labels)):
        labels[i][1] = min(labels[i][1], labels[i - 1][1] - gap)
    for y, ly, text, x in labels:
        ax.annotate(text, (x, ly), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                    color="#191919", annotation_clip=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("Best score (points)")
    ax.set_title(f"Reality Check leaderboard: best score per team over time "
                 f"({len(snaps)} snapshots, last at {snaps[-1]['t'][11:16]} UTC)", loc="left", color="#191919")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0, 101, 20))
    ax.axhline(100, color="#666666", lw=1, zorder=0)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=130)


def standings(rows: list[dict]) -> str:
    dave = next(r for r in rows if r["team_name"] == "DAVE")
    ahead = [r for r in rows if r["score"] > dave["score"]]
    lines = [f"#{r['rank']} {r['team_name']}  {r['score']:.2f}" for r in ahead]
    lines.append(f"**#{dave['rank']} DAVE  {dave['score']:.2f}**")
    return "\n".join(lines)


def changes(prev: list[dict], cur: list[dict]) -> list[str]:
    """Every team whose best score changed since the previous snapshot, new teams included."""
    before = {r["team_name"]: r["score"] for r in prev}
    return [f"#{r['rank']} {r['team_name']}: " + (f"{before[r['team_name']]:.2f} -> " if r["team_name"] in before else "new, ")
            + f"{r['score']:.2f}" for r in cur if before.get(r["team_name"]) != r["score"]]


def post(text: str) -> None:
    resp = requests.post(WEBHOOK.read_text().strip(), data={"content": text},
                         files={"file": (PLOT.name, PLOT.read_bytes(), "image/png")}, timeout=30)
    resp.raise_for_status()


if __name__ == "__main__":
    if len(sys.argv) == 1:  # redraw only
        plot()
        sys.exit()
    if sys.argv[1] == "--post-now":
        rows = json.loads(HISTORY.read_text().splitlines()[-1])["rows"]
        plot()
        post("Leaderboard tracking is on: I will post here whenever any score changes.\n" + standings(rows))
        sys.exit()
    rows = json.loads(sys.argv[1])
    assert isinstance(rows, list) and rows and "team_name" in rows[0], rows
    prev = json.loads(HISTORY.read_text().splitlines()[-1])["rows"]
    append(rows)
    plot()
    changed = changes(prev, rows)
    if changed:
        post("Leaderboard changes:\n" + "\n".join(changed) + "\n\nStandings:\n" + standings(rows))
        print("posted to Discord: " + "; ".join(changed))
    print(f"{len(rows)} teams logged; top 3: " + ", ".join(f"{r['team_name']} {r['score']}" for r in rows[:3]))
