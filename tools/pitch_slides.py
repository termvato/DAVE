"""Draw the five pitch slides (docs/pitch/slide1.png .. slide5.png, docs/pitch/pitch.pdf, a contact sheet).

  env -u PYTHONPATH .venv/bin/python tools/pitch_slides.py

Open docs/pitch.html to present them (arrow keys, space, click).
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

INK, SEC, GRID, BLUE, ORANGE, SOFT = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#eef4fc"
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "pitch"
OUT.mkdir(parents=True, exist_ok=True)


def slide(title, kicker):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    ax.text(8, 82, kicker, fontsize=15, color=BLUE, fontweight="bold", va="center")
    ax.text(8, 73.5, title, fontsize=40, color=INK, fontweight="bold", va="center")
    ax.plot([8, 152], [4.5, 4.5], color=GRID, linewidth=1.2)
    ax.text(8, 2.4, "Team DAVE  ·  Reality Check, London, 28 to 29 November 2026", fontsize=11, color=SEC, va="center")
    return fig, ax


def panel(ax, x, y, w, h, fill=SOFT, edge="none", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.6", facecolor=fill,
                                edgecolor=edge, linewidth=lw, zorder=1))


figs = []

# ---------------------------------------------------------------- 1. hook
fig, ax = slide("From 14.8 to 97.57 in 24 hours", "TEAM DAVE")
ax.text(8, 64.5, "A scripted robot policy that plans in a digital twin, then checks itself on the arm.", fontsize=21, color=SEC,
        va="center")
subs = [("sub-03", 14.80), ("sub-04", 31.06), ("sub-05", 52.40), ("sub-08", 71.39), ("sub-10", 79.89), ("sub-12", 81.07),
        ("sub-14", 82.11), ("sub-20", 84.81), ("sub-23", 85.01), ("sub-24", 92.76), ("sub-25", 94.87), ("sub-27", 95.11),
        ("sub-28", 97.16), ("sub-33", 97.44), ("sub-35", 97.57)]
c = fig.add_axes([0.07, 0.13, 0.56, 0.5])
xs = list(range(len(subs)))
ys = [s[1] for s in subs]
c.plot(xs, ys, color=BLUE, linewidth=2.4, marker="o", markersize=8, markerfacecolor=BLUE, markeredgecolor="white",
       markeredgewidth=2, zorder=3)
c.set_ylim(0, 108)
c.set_xlim(-0.6, len(subs) - 0.4)
c.set_yticks([0, 25, 50, 75, 100])
c.set_xticks([0, 4, 10, 14])
c.set_xticklabels(["Sat 13:05", "Sat afternoon", "Sun 02:29", "Sun 12:57"], fontsize=12, color=SEC)
c.tick_params(axis="y", labelsize=12, colors=SEC, length=0)
c.tick_params(axis="x", length=0, pad=8)
c.grid(axis="y", color=GRID, linewidth=1)
c.set_axisbelow(True)
for sp in ("top", "right", "left"):
    c.spines[sp].set_visible(False)
c.spines["bottom"].set_color("#c2c2c2")
for i, dy, ha in ((0, 5, "left"), (4, -10, "center"), (10, -10, "center"), (14, 5, "right")):
    c.annotate(f"{ys[i]:.2f}" if i else "14.80", (xs[i], ys[i]), xytext=(0, dy * 2.2), textcoords="offset points", ha=ha,
               fontsize=15, fontweight="bold", color=INK)
c.set_title("Judged score of our best submissions, in order", fontsize=13, color=SEC, loc="left", pad=10)
panel(ax, 108, 14, 44, 44)
ax.text(130, 51, "Our forecast for the last run", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
ax.text(130, 43, "97.57", fontsize=46, color=INK, fontweight="bold", ha="center", va="center", zorder=2)
ax.text(130, 34.5, "What the judge gave it", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
ax.text(130, 26.5, "97.57", fontsize=46, color=BLUE, fontweight="bold", ha="center", va="center", zorder=2)
ax.text(130, 18.5, "error 0.00", fontsize=15, color=SEC, ha="center", va="center", zorder=2)
ax.text(152, 2.4, "Dan  ·  Aymeric  ·  Vato  ·  Eren  ·  and a few hundred agents", fontsize=11, color=SEC, va="center", ha="right")
figs.append(fig)

# ---------------------------------------------------------------- 2. what we tried
fig, ax = slide("What we tried", "1 OF 3")
rows = [("Learned policies", "Three of us trained through the night. Best run: 26 points while the script was at 85.", "dropped"),
        ("Synthetic demonstrations", "With an expert, data was cheap: 983 episodes for about one dollar.", "fed the learned runs"),
        ("A scripted expert", "Hand-written skills for every part and seat: 96.6 points on 74 tasks with true positions.", "shipped"),
        ("Our own judge", "One submission an hour cannot be the test loop: 58 generated tasks, 32 seeds each, on Modal.", "shipped"),
        ("More speed", "A faster tap, a tap on every bolt size, a lower carry: each one lost points.", "dropped")]
for i, (head, body, tag) in enumerate(rows):
    y = 58.5 - i * 11.6
    keep = tag == "shipped"
    panel(ax, 8, y - 4.6, 144, 9.6, fill=SOFT if keep else "#f6f6f6")
    ax.text(11, y + 2.3, head, fontsize=21, color=INK, fontweight="bold", va="center", zorder=2)
    ax.text(11, y - 2.2, body, fontsize=15, color=INK if keep else SEC, va="center", zorder=2)
    ax.text(149, y + 2.3, tag, fontsize=13.5, color=BLUE if keep else SEC, fontweight="bold", va="center", ha="right", zorder=2)
figs.append(fig)

# ---------------------------------------------------------------- 3. how it works
fig, ax = slide("How it works: imagine first, then act", "ARCHITECTURE")
boxes = [("1  See", ["segment the wrist image", "U-Net on ResNet-18,", "11 classes"]),
         ("2  Locate", ["pixels to 3D poses,", "mesh fit and a small", "correction net"]),
         ("3  Twin", ["rebuild the scene in a", "copy of the organisers'", "MuJoCo simulator"]),
         ("4  Plan", ["a scripted expert solves", "the task there; it must", "survive 3 shifted scenes"]),
         ("5  Replay", ["16 moves at a time,", "readings compared with", "the twin's prediction"])]
w, gap, x0, y0, h = 26, 3.5, 8, 36, 24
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
ax.plot([xl, xl, x0 + w / 2], [y0 - 0.6, 24, 24], color=ORANGE, linewidth=2.4, zorder=1)
ax.annotate("", xy=(x0 + w / 2, y0 - 0.6), xytext=(x0 + w / 2, 24),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=2.4, mutation_scale=18))
ax.text(80, 24, "readings differ from the twin?  stop, lift, look again, replan", fontsize=16, color=INK, ha="center",
        va="center", bbox=dict(facecolor="white", edgecolor="none", pad=6), zorder=3)
ax.text(8, 13, "Blue outline: the only learned parts, two small vision nets trained during the event. "
        "Everything else is geometry and physics.", fontsize=15, color=SEC, va="center")
figs.append(fig)

# ---------------------------------------------------------------- 4. what worked
fig, ax = slide("What worked", "2 OF 3")
tiles = [("0.00", "forecast error on our last run", "forecast 97.57, judged 97.57"),
         ("+7.8", "points from the tap", "the empty gripper comes back and pushes the bolt home"),
         ("57% → 100%", "precision on a nut standing on its edge", "knocked over with the gripper turned, so the grasp centres it"),
         ("0 of 8 → 6 of 8", "real-arm rehearsal in simulation", "after the recordings showed the fixture 21 mm from nominal")]
for i, (big, head, body) in enumerate(tiles):
    x = 8 + (i % 2) * 74
    y = 37.5 - (i // 2) * 28.5
    panel(ax, x, y, 70, 25)
    ax.text(x + 4, y + 17.3, big, fontsize=40, color=BLUE, fontweight="bold", va="center", zorder=2)
    ax.text(x + 4, y + 9, head, fontsize=18, color=INK, fontweight="bold", va="center", zorder=2)
    ax.text(x + 4, y + 4.2, body, fontsize=13.5, color=SEC, va="center", zorder=2)
figs.append(fig)

# ---------------------------------------------------------------- 5. why it's cool
fig, ax = slide("Why it's cool", "3 OF 3")
lines = [("It imagines the whole task before it moves.", "In a copy of the organisers' own physics."),
         ("It knows when it is wrong.", "Every 16 moves it checks reality against the twin and replans."),
         ("It forecast its own score to the hundredth.", "Because we built a judge of our own first."),
         ("Four people, a few hundred agents.", "One human at the submit button.")]
for i, (head, body) in enumerate(lines):
    y = 61 - i * 10.6
    ax.add_patch(FancyBboxPatch((8, y - 2.6), 1.1, 6.4, boxstyle="round,pad=0,rounding_size=0.5", facecolor=BLUE,
                                edgecolor="none"))
    ax.text(12.5, y + 2.4, head, fontsize=24, color=INK, fontweight="bold", va="center")
    ax.text(12.5, y - 1.8, body, fontsize=15.5, color=SEC, va="center")
panel(ax, 8, 9, 144, 11.5, fill=INK)
ax.text(80, 14.8, "Plan in the twin, verify on the arm, let the judge tune each task.", fontsize=23, color="white",
        fontweight="bold", ha="center", va="center", zorder=2)
figs.append(fig)

with PdfPages(OUT / "pitch.pdf") as pdf:
    for i, f in enumerate(figs, 1):
        f.savefig(OUT / f"slide{i}.png", dpi=120, facecolor="white")
        pdf.savefig(f, facecolor="white")

sheet, axes = plt.subplots(3, 2, figsize=(16, 13.5), dpi=70)
for a in axes.ravel():
    a.axis("off")
for i in range(5):
    axes.ravel()[i].imshow(plt.imread(OUT / f"slide{i + 1}.png"))
sheet.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.02, hspace=0.02)
sheet.savefig(OUT / "contact.png", facecolor="#888888")
print("wrote", OUT)
