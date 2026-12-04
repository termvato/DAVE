"""Draw the two figures at the top of README.md (assets/readme_climb.png, assets/readme_architecture.png).

  env -u PYTHONPATH .venv/bin/python tools/readme_figures.py

Same content as slides 1 and 3 of the five-slide pitch (tools/pitch_slides.py), without the slide frame.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, SEC, GRID, BLUE, ORANGE, SOFT = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#eef4fc"
OUT = pathlib.Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(exist_ok=True)


def panel(ax, x, y, w, h, fill=SOFT, edge="none", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.6", facecolor=fill,
                                edgecolor=edge, linewidth=lw, zorder=1))


# ---------------------------------------------------------------- score climb and the last forecast
subs = [("sub-03", 14.80), ("sub-04", 31.06), ("sub-05", 52.40), ("sub-08", 71.39), ("sub-10", 79.89), ("sub-12", 81.07),
        ("sub-14", 82.11), ("sub-20", 84.81), ("sub-23", 85.01), ("sub-24", 92.76), ("sub-25", 94.87), ("sub-27", 95.11),
        ("sub-28", 97.16), ("sub-33", 97.44), ("sub-35", 97.57)]
fig = plt.figure(figsize=(16, 6.4), dpi=110)
fig.patch.set_facecolor("white")
c = fig.add_axes([0.05, 0.12, 0.62, 0.74])
xs = list(range(len(subs)))
ys = [s[1] for s in subs]
c.plot(xs, ys, color=BLUE, linewidth=2.4, marker="o", markersize=8, markerfacecolor=BLUE, markeredgecolor="white",
       markeredgewidth=2, zorder=3)
c.set_ylim(0, 108)
c.set_xlim(-0.6, len(subs) - 0.4)
c.set_yticks([0, 25, 50, 75, 100])
c.set_xticks([0, 4, 10, 14])
c.set_xticklabels(["Sat 13:05", "Sat 16:43", "Sun 02:29", "Sun 12:57"], fontsize=13, color=SEC)
c.tick_params(axis="y", labelsize=13, colors=SEC, length=0)
c.tick_params(axis="x", length=0, pad=8)
c.grid(axis="y", color=GRID, linewidth=1)
c.set_axisbelow(True)
for sp in ("top", "right", "left"):
    c.spines[sp].set_visible(False)
c.spines["bottom"].set_color("#c2c2c2")
for i, dx, dy, ha in ((0, 14, -16, "left"), (4, 6, -26, "left"), (10, 0, -26, "center"), (14, 0, 12, "right")):
    c.annotate(f"{ys[i]:.2f}", (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=16,
               fontweight="bold", color=INK)
c.set_title("Judged score of each new best submission, in order (London time)", fontsize=14, color=SEC, loc="left",
            pad=12)
ax = fig.add_axes([0.70, 0.0, 0.30, 1.0])
ax.set_xlim(0, 48)
ax.set_ylim(0, 64)
ax.axis("off")
panel(ax, 3, 7, 41, 50)
ax.text(23.5, 50, "Our forecast for the last run", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
ax.text(23.5, 41.5, "97.57", fontsize=44, color=INK, fontweight="bold", ha="center", va="center", zorder=2)
ax.text(23.5, 31, "What the judge gave it", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
ax.text(23.5, 22.5, "97.57", fontsize=44, color=BLUE, fontweight="bold", ha="center", va="center", zorder=2)
ax.text(23.5, 12.5, "error 0.00", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
fig.savefig(OUT / "readme_climb.png", dpi=110, facecolor="white")

# ---------------------------------------------------------------- architecture
fig = plt.figure(figsize=(16, 5.2), dpi=110)
fig.patch.set_facecolor("white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160)
ax.set_ylim(0, 52)
ax.axis("off")
boxes = [("1  See", ["segment the wrist image", "U-Net on ResNet-18,", "11 classes"]),
         ("2  Locate", ["pixels to 3D poses,", "mesh fit and a small", "correction net"]),
         ("3  Twin", ["rebuild the scene in a", "copy of the organisers'", "MuJoCo simulator"]),
         ("4  Plan", ["a scripted expert solves", "the task there; it must", "survive 3 shifted scenes"]),
         ("5  Replay", ["16 moves at a time,", "readings compared with", "the twin's prediction"])]
w, gap, x0, y0, h = 26, 3.5, 8, 24, 24
for i, (head, lines) in enumerate(boxes):
    x = x0 + i * (w + gap)
    learned = i < 2
    panel(ax, x, y0, w, h, fill=SOFT, edge=BLUE if learned else "#c2c2c2", lw=2 if learned else 1.2)
    ax.text(x + w / 2, y0 + h - 5, head, fontsize=21, color=INK, fontweight="bold", ha="center", va="center", zorder=2)
    for j, ln in enumerate(lines):
        ax.text(x + w / 2, y0 + h - 11.5 - j * 4, ln, fontsize=13.2, color=SEC, ha="center", va="center", zorder=2)
    if i < 4:
        ax.annotate("", xy=(x + w + gap - 0.3, y0 + h / 2), xytext=(x + w + 0.3, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=2, mutation_scale=18))
xl = x0 + 4 * (w + gap) + w / 2
ax.plot([xl, xl, x0 + w / 2], [y0 - 0.6, 13, 13], color=ORANGE, linewidth=2.4, zorder=1)
ax.annotate("", xy=(x0 + w / 2, y0 - 0.6), xytext=(x0 + w / 2, 13),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=2.4, mutation_scale=18))
ax.text(80, 13, "readings differ from the twin?  stop, lift, look again, replan", fontsize=16, color=INK, ha="center",
        va="center", bbox=dict(facecolor="white", edgecolor="none", pad=6), zorder=3)
ax.text(8, 4, "Blue outline: the only learned parts, small vision nets trained during the event. "
        "Everything else is geometry and physics.", fontsize=14, color=SEC, va="center")
fig.savefig(OUT / "readme_architecture.png", dpi=110, facecolor="white")
print("wrote", OUT / "readme_climb.png", "and", OUT / "readme_architecture.png")
