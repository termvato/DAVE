"""Tables for the code-as-policy rehearsal.

  env -u PYTHONPATH .venv/bin/python isaac_standin/cap/cap_analyze.py perc data/cap/capnet_testpreds.npz
  env -u PYTHONPATH .venv/bin/python isaac_standin/cap/cap_analyze.py loop isaac_standin/cap/results/eval_*.json
"""
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np

PHASES = ["view0", "go_pocket", "look_pocket", "go_part", "look_part", "descend", "close", "lift", "transit", "pause",
          "insert", "release", "retreat", "verify", "home", "done", "retry_up", "search", "fail"]
GROUPS = {"home view (view0, search)": ["view0", "search", "home"],
          "going to pocket/part (go_*)": ["go_pocket", "go_part", "retry_up"],
          "hover look (look_*)": ["look_pocket", "look_part"],
          "descend/close (part, empty hand)": ["descend", "close"],
          "carrying (lift, transit, pause)": ["lift", "transit", "pause"],
          "insert/release": ["insert", "release"],
          "retreat/verify": ["retreat", "verify"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def perc(path):
    import torch
    from cap_net import decode
    z = np.load(path)
    d = {k: v.numpy() for k, v in decode(torch.from_numpy(z["preds"])).items()}
    ph = np.array([PHASES[int(p)] for p in z["phase"]])
    rows = []
    out = {}
    for tgt, rel, psi, vis, dist in (("part", "part_rel", "part_psi", "part_vis", "part_dist"),
                                     ("pocket", "pocket_rel", "pocket_psi", "pocket_vis", "pocket_dist")):
        v = z[vis] > 0.5
        e = d[tgt + "_p"] - z[rel]
        exy = np.linalg.norm(e[:, :2], axis=1) * 1000
        ez = np.abs(e[:, 2]) * 1000
        eyaw = np.degrees(np.abs(wrap(4 * (d[tgt + "_psi"] - z[psi])) / 4))
        if tgt == "part":  # in hand: the part is close to the camera; report separately
            hand = z["in_hand"] > 0.5
        else:
            hand = np.zeros(len(v), bool)
        pv = d[tgt + "_vis"] > 0.5
        res = dict(n=int(len(v)), n_visible=int(v.sum()), vis_acc=round(float((pv == v).mean()), 4),
                   vis_false_neg=int((~pv & v).sum()), vis_false_pos=int((pv & ~v).sum()))

        def stats(mask):
            if mask.sum() == 0:
                return None
            return dict(n=int(mask.sum()), xy_med=round(float(np.median(exy[mask])), 1),
                        xy_p90=round(float(np.percentile(exy[mask], 90)), 1),
                        z_med=round(float(np.median(ez[mask])), 1), yaw_med=round(float(np.median(eyaw[mask])), 2),
                        yaw_p90=round(float(np.percentile(eyaw[mask], 90)), 2))
        res["all_visible"] = stats(v)
        res["by_distance"] = {}
        bins = [0, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 2.0]
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = v & (z[dist] >= lo) & (z[dist] < hi)
            if tgt == "part":
                m &= ~hand
            s = stats(m)
            if s:
                res["by_distance"][f"{lo:.2f}-{hi:.2f} m"] = s
        res["by_phase_group"] = {}
        for g, names in GROUPS.items():
            m = v & np.isin(ph, names)
            s = stats(m)
            if s:
                res["by_phase_group"][g] = s
        if tgt == "part":
            res["in_hand"] = stats(v & hand)
        out[tgt] = res
    for k, lab in (("seated", "seated"), ("in_hand", "in_hand")):
        y = z[lab] > 0.5
        p = d[k] > 0.5
        m_ver = np.isin(ph, ["verify", "retreat"])
        out[k] = dict(acc_all=round(float((p == y).mean()), 4), n_pos=int(y.sum()),
                      acc_verify_frames=round(float((p[m_ver] == y[m_ver]).mean()), 4) if m_ver.any() else None,
                      n_verify=int(m_ver.sum()),
                      false_pos_verify=int((p & ~y & m_ver).sum()), false_neg_verify=int((~p & y & m_ver).sum()))
    return out


def loop(paths):
    eps = []
    for p in paths:
        J = json.load(open(p))
        for e in J["episodes"]:
            e["_run"] = (J["meta"].get("ctrl"), J["meta"].get("tag") or "")
            eps.append(e)
    runs = defaultdict(list)
    for e in eps:
        runs[e["_run"]].append(e)
    res = {}
    for (ctrl, tag), E in runs.items():
        r = {}
        for sub, f in (("all", lambda e: True), ("in_range", lambda e: e["kind"] == "nominal"),
                       ("ood_part", lambda e: e["kind"] == "ood_part"), ("ood_fixture", lambda e: e["kind"] == "ood_fixture")):
            S = [e for e in E if f(e)]
            if not S:
                continue
            k = sum(e["success"] for e in S)
            lo, hi = wilson(k, len(S))
            ts = [e["t_success_s"] for e in S if e["success"]]
            r[sub] = dict(k=k, n=len(S), rate=round(k / len(S), 3), wilson95=[round(lo, 3), round(hi, 3)],
                          t_med=round(float(np.median(ts)), 2) if ts else None,
                          t_p90=round(float(np.percentile(ts, 90)), 2) if ts else None)
        r["fail_types"] = dict(Counter(e["fail"] for e in E if not e["success"]))
        r["xy_err_mm_success_med"] = round(float(np.median([e["xy_err_mm"] for e in E if e["success"]] or [np.nan])), 2)
        if "retries" in E[0]:
            r["first_attempt_success"] = sum(e["success"] and e["retries"] == 0 for e in E)
            r["episodes_with_retry"] = sum(e["retries"] > 0 for e in E)
            r["empty_closes"] = sum(e["empty_closes"] for e in E)
            r["drops"] = sum(e["drops"] for e in E)
        if "verify_fp" in E[0]:
            r["verify_false_pos"] = sum(e["verify_fp"] for e in E)
            r["verify_false_neg"] = sum(e["verify_fn"] for e in E)
            r["final_phases"] = dict(Counter(e["final_phase"] for e in E))
            pk = np.array([e["pocket_err_at_freeze"] for e in E], float)
            pt = np.array([e["part_err_at_look"] for e in E], float)
            r["pocket_est_err_at_freeze"] = dict(xy_med_mm=round(float(np.nanmedian(pk[:, 0])), 2),
                                                 xy_p90_mm=round(float(np.nanpercentile(pk[:, 0], 90)), 2),
                                                 z_med_mm=round(float(np.nanmedian(np.abs(pk[:, 1]))), 2),
                                                 yaw_med_deg=round(float(np.nanmedian(pk[:, 2])), 2))
            r["part_est_err_at_look"] = dict(xy_med_mm=round(float(np.nanmedian(pt[:, 0])), 2),
                                             xy_p90_mm=round(float(np.nanpercentile(pt[:, 0], 90)), 2),
                                             z_med_mm=round(float(np.nanmedian(np.abs(pt[:, 1]))), 2),
                                             yaw_med_deg=round(float(np.nanmedian(pt[:, 2])), 2))
        res[f"{ctrl}{'/' + tag if tag else ''}"] = r
    return res


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    if sys.argv[1] == "perc":
        print(json.dumps(perc(sys.argv[2]), indent=1))
    else:
        print(json.dumps(loop(sys.argv[2:]), indent=1))
