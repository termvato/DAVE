import json, sys, numpy as np
rows = json.load(open(sys.argv[1] + "/rows.json")) + [dict(r, camera=r.get("camera", "real")) for r in json.load(open(sys.argv[2] + "/rows.json")) if r["seg"] == "robust"]
def stats(cam):
    R = [r for r in rows if r["camera"] == cam and r["seg"] == "robust"]
    fx = np.array([r["fixture_off_mm"] for r in R if r["tag"] == "f0" and r["fixture_iou"] > 0.5])
    out = []
    for r in R:
        if not r["vertical"]: continue
        c = [p for p in r["parts"] if np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]) <= 0.09 and p["px"] >= 150 and not p["on_fixture"]]
        if c:
            p = min(c, key=lambda p: np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]))
            out.append((1000 * (p["xy"][0] - r["pick_xy"][0]), 1000 * (p["xy"][1] - r["pick_xy"][1]), r["cam_height"], r["ep"]))
    a = np.array(out)
    return fx, a
print(f"{'camera':10s} | fixture at home vs nominal (mm): dx / dy median, within 10 mm | part seen vs where the arm picked it (mm): dx / dy median, distance median, within 15 mm")
for cam, label in (("model", "sim model"), ("aymeric", "Aymeric"), ("real", "mine")):
    fx, a = stats(cam)
    dist = np.hypot(a[:, 0], a[:, 1])
    roll = a[a[:, 3] >= 59]
    print(f"{label:10s} | {np.median(fx[:,0]):+6.1f} / {np.median(fx[:,1]):+5.1f}, {int(((np.abs(fx[:,0])<=10)&(np.abs(fx[:,1])<=10)).sum())}/{len(fx)} | n={len(a)}: {np.median(a[:,0]):+6.1f} / {np.median(a[:,1]):+5.1f}, {np.median(dist):5.1f}, {int((dist<=15).sum())}/{len(a)} | rollouts only n={len(roll)}: {np.median(roll[:,0]):+6.1f} / {np.median(roll[:,1]):+5.1f} | camera high (>0.45 m) dx {np.median(a[a[:,2]>0.45][:,0]):+.1f}, low (<0.3 m) dx {np.median(a[a[:,2]<0.3][:,0]):+.1f}")
