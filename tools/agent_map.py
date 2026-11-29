"""Draw the map of the agent harness (docs/AGENT_HARNESS.md): who briefs whom, and how a change reaches the judge.

  env -u PYTHONPATH .venv/bin/python tools/agent_map.py        # writes assets/agent_map.png and assets/agent_map.svg
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK = "#1f2933"
MUTED = "#52606d"
LINE = "#7b8794"
KINDS = {  # fill, edge
    "people": ("#fdf0d5", "#c98a1b"),
    "lead": ("#dbe9fb", "#2f6fbf"),
    "agent": ("#eceff4", "#7b8794"),
    "release": ("#dff3e4", "#3a8f57"),
    "outside": ("#f6e3e3", "#b85450"),
}

fig, ax = plt.subplots(figsize=(14, 10.2), dpi=150)
ax.set_xlim(0, 140)
ax.set_ylim(0, 102)
ax.axis("off")
fig.patch.set_facecolor("white")


def box(x, y, w, h, kind, title, lines):
    fill, edge = KINDS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", linewidth=1.6,
                                facecolor=fill, edgecolor=edge, zorder=2))
    n = len(lines)
    top = y + h / 2 + (n * 2.35) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, top - 2.9 - i * 2.35, ln, ha="center", va="center", fontsize=9.2, color=MUTED, zorder=3)


def arrow(p, q, both=False, color=LINE):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, linewidth=1.5,
                                shrinkA=0, shrinkB=0, mutation_scale=13))


def line(points, color=LINE):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=1.5, zorder=1, solid_capstyle="round")


def label(x, y, text, ha="center", rotation=0, size=8.8):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=INK, rotation=rotation, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.4))


ax.text(4, 98.5, "Team DAVE: how the agents were run", fontsize=16, fontweight="bold", color=INK, va="center")
ax.text(4, 95.2, "Reality Check hackathon, 27 to 29 November 2026. One lead session checks and releases; agents "
        "build one change each; the judge's own scores close the loop.", fontsize=9.6, color=MUTED, va="center")

# row 1: people
box(30, 80, 42, 10, "people", "Vato (human)", ["sets goals, decides, says \"give NN\"", "the only one who presses submit"])
box(84, 80, 50, 10, "people", "Teammates and their agents", ["Dan, Aymeric, Eren", "talk through team repo issues and pull requests"])

# row 2: the lead and its state
box(4, 58, 24, 14, "lead", "State file", ["LEAD_STATE.md", "rewritten at each milestone", "printed back after", "context is compacted"])
box(34, 58, 72, 14, "lead", "Lead session (Claude Code)", ["writes briefs, integrates, gates, packages", "checks every reported number before it ships",
                                                             "about 12,400 model calls over the weekend"])

# row 3: workers
box(4, 36, 36, 14, "agent", "Builder agents", ["one change each, in its own worktree", "behind a switch that is off by default",
                                               "report before and after numbers"])
box(46, 36, 28, 14, "agent", "Reviewer agents", ["read-only", "audit results, diffs, packages", "not shown the lead's conclusion"])
box(80, 36, 30, 14, "agent", "Devin", ["42 issues, 24 pull requests", "changes measurable on the", "scripted expert alone"])

# row 4: release pipeline
box(4, 15, 40, 13, "release", "Gate", ["self-test, real-arm replay, action hashes", "scoring runs on Modal and a Brev box",
                                       "paired seeds, with and without safety stops"])
box(49, 15, 25, 13, "release", "Package", ["scramble names", "apply real-arm patch", "re-run the checks"])
box(79, 15, 27, 13, "release", "Public release", ["dave-policy, tag sub-NN", "Hugging Face weights", "only after \"give NN\""])
box(111, 15, 26, 13, "outside", "Organisers' judge", ["fixed scenes per task", "per-task scores"])
box(111, 1.5, 26, 8.5, "outside", "Real arm", ["runs the best-scoring build"])

# people <-> lead
arrow((51, 80), (51, 72), both=True)
label(51, 76, "goals, decisions  /  asks tagged ACTION, DECISION, CHECK")
arrow((100, 80), (100, 72), both=True)
label(113, 76, "findings, patches, rehearsals")

# lead <-> state
arrow((28, 65), (34, 65), both=True)

# lead <-> workers
arrow((40, 58), (30, 50), both=True)
label(25, 54, "brief  /  report")
arrow((62, 58), (60, 50), both=True)
label(61, 54, "audit  /  findings")
arrow((92, 58), (95, 50), both=True)
label(97, 54, "issues  /  pull requests")
for i, ln in enumerate(["126 agent runs, 74 worktrees", "at most two agents at a time", "for most of the event"]):
    ax.text(4, 88 - i * 2.6, ln, fontsize=9.2, color=MUTED, va="center", style="italic")

# workers -> gate (the lead cherry-picks what measured well)
line([(18, 36), (18, 32)])
line([(95, 36), (95, 32), (18, 32)])
arrow((18, 32), (18, 28))
label(48, 32, "the lead cherry-picks what measured well onto a holding branch")

# pipeline
arrow((44, 21.5), (49, 21.5))
arrow((74, 21.5), (79, 21.5))
arrow((106, 21.5), (111, 21.5))
label(108.5, 12.4, "Vato submits", size=8.4)
arrow((124, 15), (124, 10))
label(130.5, 12.5, "top 3", size=8.4)

# feedback loop: judged scores back to the lead
line([(124, 28), (124, 65)], color=KINDS["outside"][1])
arrow((124, 65), (106, 65), color=KINDS["outside"][1])
label(124, 46, "judged per-task scores decide\nwhich switches each task keeps", size=8.8)

out = pathlib.Path(__file__).resolve().parents[1] / "assets"
out.mkdir(exist_ok=True)
fig.savefig(out / "agent_map.png", dpi=150, bbox_inches="tight", facecolor="white")
fig.savefig(out / "agent_map.svg", bbox_inches="tight", facecolor="white")
print("wrote", out / "agent_map.png", "and", out / "agent_map.svg")
