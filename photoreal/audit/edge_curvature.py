"""Lens distortion check: the straight table front edge in wrist frames at the home pose.

Detects the edge row per column (strongest vertical gradient in a band), drops outliers (gripper), fits a line
and a parabola; the parabola's sag over the image width is the bow a radial distortion would add.
"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from common import *  # noqa: E402,F403

sags, offs = [], []
for ep in range(0, 90, 6):
    im = frames(ep, "wrist", [0])[0].astype(float)
    g = cv2.GaussianBlur(im.mean(-1), (5, 5), 0)
    gy = np.diff(g, axis=0)
    xs = np.arange(2, 638, 4)
    ys = np.array([240 + np.argmax(np.abs(gy[240:300, x])) + 0.5 for x in xs])
    keep = np.ones(len(xs), bool)
    for _ in range(5):
        p = np.polyfit(xs[keep], ys[keep], 2)
        r = np.abs(ys - np.polyval(p, xs))
        keep = r < max(1.5, 2.5 * np.median(r[keep]))
    p1 = np.polyfit(xs[keep], ys[keep], 1)
    sag = p[0] * 320 ** 2  # parabola height between centre and edges, px
    sags.append(sag)
    offs.append(np.polyval(p1, 320) - 180)
    print(f"ep {ep:2d} inliers {keep.sum():3d}/{len(xs)} edge row at centre {np.polyval(p1, 320):.1f} "
          f"line rms {np.std(ys[keep]-np.polyval(p1, xs[keep])):.2f} px  parabola sag {sag:+.2f} px")
print("median sag px", np.median(sags), "median edge offset from centre px", np.median(offs))
