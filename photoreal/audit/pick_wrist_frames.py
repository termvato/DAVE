"""Wrist frames that see the whole fixture at varied camera heights, gripper open (nothing held)."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

s = Sim(320, 180)
wid = s.m.camera("wrist").id
picks = {}
for ep in sorted(episodes()):
    st = states(ep)
    cand = []
    for f in range(0, len(st), 4):
        if st[f, 6] < 0.7:
            continue
        s.set_state(st[f])
        seg = s.segment("wrist") == 2
        if seg.sum() < 300 or seg[0].any() or seg[-1].any() or seg[:, 0].any() or seg[:, -1].any():
            continue
        h = s.d.cam_xpos[wid][2]
        cand.append((f, round(float(h), 3), int(seg.sum())))
    if cand:
        hs = np.array([c[1] for c in cand])
        # lowest, highest, and home
        sel = {cand[0][0], cand[int(hs.argmin())][0], cand[int(hs.argmax())][0]}
        picks[ep] = sorted((c for c in cand if c[0] in sel))
        print(ep, picks[ep])
(TMP / "wrist_picks.json").write_text(json.dumps(picks))
