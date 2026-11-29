"""Chart of our scorer against the judged total, sub-10 and later: for each submission run on the look-alike set, the
number we report (plain weighted mean, report.py headline) and the rejected mean minus one standard deviation
calibration of headline.json, which fitted six submissions and missed the others.   uv run --no-project --with matplotlib --with numpy python tracks/D_eval/headline_plot.py OUT.png"""
import json
import statistics
import sys
from pathlib import Path

import report

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ultisim" / "benchmarks"))
import chart_theme as th  # the shared chart theme (palette, axes)

plt = th.plt

HERE = Path(__file__).resolve().parent
cal = json.loads((HERE / "headline.json").read_text())
groups = json.loads((HERE / "like_set.json").read_text())["groups"]
judged = {b: j["total"] for b, j in json.loads((HERE / "judged.json").read_text())["builds"].items() if int(b[4:]) >= 10}
need = {*report.PUBLIC, *(t for ts in groups.values() for t in ts)}
old = cal["rejected"]
pts = {}
for b in sorted(judged):
    files = [HERE / "results" / old["fitted_on"][b]] if b in old["fitted_on"] else sorted((HERE / "results").glob(f"like-s{b[4:]}_like_r32_[0-9]*.json"))
    eps = report.load(str(files[-1]))[1] if files else []
    if need <= {e["task"] for e in eps}:
        pts[b] = (report.headline(eps, groups, old), report.headline(eps, groups, cal))
seen = [b for b in pts if b in old["fitted_on"]]
unseen = [b for b in pts if b not in old["fitted_on"]]
gap = lambda bs, i: statistics.mean(abs(pts[b][i] - judged[b]) for b in bs)
corr = statistics.correlation([pts[b][1] for b in pts], [judged[b] for b in pts])
lo, hi, step = th.nice_linear_limits(min(min(min(v) for v in pts.values()), min(judged[b] for b in pts)) - 1, 100)
fig, a = plt.subplots(figsize=(9.5, 8.6), dpi=150)
fig.patch.set_facecolor(th.BG)
th.style_axes(a)
a.plot([lo, hi], [lo, hi], color=th.MUTED, lw=1.2, ls="--", zorder=1, label="our number = judged total")
for b, (rej, _) in pts.items():
    a.plot([rej, pts[b][1]], [judged[b]] * 2, color="#C9C9C9", lw=0.9, zorder=2)
a.scatter([pts[b][0] for b in seen], [judged[b] for b in seen], facecolors="none", edgecolors=th.MUTED, marker="s", s=70, zorder=3,
          label=f"rejected: mean - 1 standard deviation, the six it was fitted on (mean gap {gap(seen, 0):.2f})")
a.scatter([pts[b][0] for b in unseen], [judged[b] for b in unseen], facecolors="none", edgecolors=th.MUTED, marker="D", s=70, zorder=3,
          label=f"rejected, submissions its fit never saw (mean gap {gap(unseen, 0):.2f})")
a.scatter([pts[b][1] for b in pts], [judged[b] for b in pts], c=th.ULTISIM, edgecolors=th.INK, linewidths=0.8, s=95, zorder=4,
          label=f"the number we report: plain mean over 32 seeds (correlation {corr:.3f}, mean gap {gap(list(pts), 1):.2f})")
order = sorted(pts, key=lambda b: (judged[b] > 90, pts[b][1] if judged[b] <= 90 else -judged[b]))  # labels fanned out: upper left, lower right above 90
for i, b in enumerate(order):
    k = sum(1 for c in order[:i] if (judged[c] > 90) == (judged[b] > 90))
    a.annotate(b, (pts[b][1], judged[b]), textcoords="offset points", xytext=(30, -14 - 16 * k) if judged[b] > 90 else (-75, 18 + 21 * k),
               fontsize=th.ANNOT_SIZE, color=th.INK, arrowprops={"arrowstyle": "-", "color": "#9A9A9A", "lw": 0.7}, zorder=6)
a.set_xlabel("Our internal number"); a.set_ylabel("Judged total (external scorer)")
a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_xticks([lo + k * step for k in range(round((hi - lo) / step) + 1)]); a.set_yticks(a.get_xticks())
a.legend(loc="lower right", fontsize=th.ANNOT_SIZE, frameon=False)
fig.suptitle("Our scorer against the judged total", fontsize=th.TITLE_SIZE, fontweight="bold", color=th.INK, x=0.02, ha="left")
a.set_title(f"Weighted mean score on the look-alike tasks, 32 seeds per task, {len(pts)} judged submissions",
            fontsize=th.ANNOT_SIZE, color=th.MUTED, loc="left", fontweight="normal", pad=12)
fig.tight_layout(); fig.savefig(sys.argv[1], facecolor=th.BG)
for b in pts:
    print(f"{b}: rejected {pts[b][0]:6.2f}  reported {pts[b][1]:6.2f}  judged {judged[b]:6.2f}")
