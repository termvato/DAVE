"""Real wrist frames vs sim wrist render at matched gripper openings (bottom half of the image)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from common import *  # noqa: E402,F403

s = Sim()
rows = []
for target in [0.02, 0.2, 0.35, 0.5, 0.65, 0.8]:
    best = None
    for ep in range(59, 90):
        st = states(ep)
        i = int(np.argmin(np.abs(st[:, 6] - target)))
        if best is None or abs(st[i, 6] - target) < best[0]:
            best = (abs(st[i, 6] - target), ep, i)
    _, ep, i = best
    st = states(ep)
    s.set_state(st[i])
    real = frames(ep, "wrist", [i])[0]
    rgb = s.rgb("wrist")
    lab = s.segment("wrist")
    o = real.copy()
    o[cv2.Canny((lab == 1).astype(np.uint8) * 255, 50, 150) > 0] = [255, 0, 0]
    cv2.putText(o, f"ep {ep} f {i} grip {st[i, 6]:.2f}", (8, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    rows.append(np.concatenate([o[180:], rgb[180:]], 1))
Image.fromarray(np.concatenate(rows, 0)).save(TMP / "fingers.png")
