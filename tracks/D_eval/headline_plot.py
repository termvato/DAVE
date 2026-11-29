"""Chart of our scorer against the judged total, sub-10 and later: for each submission run on the look-alike set, the
plain weighted mean (before) and the headline number of report.py (after). Builds outside headline.json's fitted_on
were never seen by the fit.   uv run --no-project --with matplotlib python tracks/D_eval/headline_plot.py OUT.png"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import report

HERE = Path(__file__).resolve().parent
cal = json.loads((HERE / "headline.json").read_text())
groups = json.loads((HERE / "like_set.json").read_text())["groups"]
judged = {b: j["total"] for b, j in json.loads((HERE / "judged.json").read_text())["builds"].items() if int(b[4:]) >= 10}
need = {*report.PUBLIC, *(t for ts in groups.values() for t in ts)}
pts = {}
for b in sorted(judged):
    files = [HERE / "results" / cal["fitted_on"][b]] if b in cal["fitted_on"] else sorted((HERE / "results").glob(f"like-s{b[4:]}_like_r32_[0-9]*.json"))
    eps = report.load(str(files[-1]))[1] if files else []
    if need <= {e["task"] for e in eps}:
        pts[b] = (report.headline(eps, groups, {"sd": 0.0, "intercept": 0.0, "slope": 1.0}), report.headline(eps, groups, cal))
seen = [b for b in pts if b in cal["fitted_on"]]
unseen = [b for b in pts if b not in cal["fitted_on"]]
gap = lambda bs, i: statistics.mean(abs(pts[b][i] - judged[b]) for b in bs)
lo = min(min(min(v) for v in pts.values()), min(judged[b] for b in pts)) - 2
fig, a = plt.subplots(figsize=(7.8, 7.2), dpi=140)
a.plot([lo, 100], [lo, 100], color="#999", lw=1, ls="--", label="our number = judged")
for b, (before, after) in pts.items():
    a.annotate("", (after, judged[b]), (before, judged[b]), arrowprops={"arrowstyle": "->", "color": "#bbb", "lw": 0.8})
a.scatter([pts[b][0] for b in pts], [judged[b] for b in pts], c="#3b6fb6", s=45, zorder=3, label=f"before: plain mean over 32 seeds (mean gap {gap(list(pts), 0):.2f})")
a.scatter([pts[b][1] for b in seen], [judged[b] for b in seen], c="#d1602d", marker="s", s=55, zorder=4, label=f"headline, builds used for the fit (mean gap {gap(seen, 1):.2f})")
if unseen:
    a.scatter([pts[b][1] for b in unseen], [judged[b] for b in unseen], c="#2a9d5c", marker="D", s=55, zorder=5, label=f"headline, builds the fit never saw (mean gap {gap(unseen, 1):.2f})")
for i, b in enumerate(pts):
    a.annotate(b, (pts[b][1], judged[b]), textcoords="offset points", xytext=(-14, (7, -13)[i % 2]), fontsize=8)
a.set_xlabel("our internal number"); a.set_ylabel("judged total (external)"); a.grid(alpha=0.3); a.set_xlim(lo, 100); a.set_ylim(lo, 100)
a.legend(loc="upper left", fontsize=8)
a.set_title(f"Our scorer against the judged total, sub-10 and later\nheadline = {cal['intercept']:.2f} + {cal['slope']:.3f} x weighted (task mean - {cal['sd']:g} standard deviation), look-alike set, 32 seeds", fontsize=8.5)
fig.tight_layout(); fig.savefig(sys.argv[1])
for b in pts:
    print(f"{b}: before {pts[b][0]:6.2f}  headline {pts[b][1]:6.2f}  judged {judged[b]:6.2f}  {'fit' if b in seen else 'unseen'}")
