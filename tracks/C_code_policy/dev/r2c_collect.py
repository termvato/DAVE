"""R2C: record close-look (refine) frames with ground truth, for offline pose-fitter tests.

  RC_EXTRA_PACKS=... python dev/r2c_collect.py --task c2_lean16 --seeds 0-3 --out /path/frames.pkl [--profile eval]

Runs the normal camera pipeline (twin on); at every close look it stores the wrist frame's segmentation, the
camera pose, the instance mask the heuristic used, the heuristic PartState and the truth of every part.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402
import run  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy import perception as PC  # noqa: E402

REC: list = []
FIX: list = []
_LAST = {}
ENV = [None]


def install():
    orig_look = PC.Perceiver.look
    orig_est = PC.estimate_part
    orig_refine = PC.Perceiver._refine

    def look(self, obs):
        out = orig_look(self, obs)
        _LAST["look"] = (out[1], out[2], out[3], np.array(obs["proprio"]["joint_pos"]))
        return out

    def est(inst, K, cp, cR, fixture=None, force=None):
        _LAST["est"] = (inst, K, fixture, force)
        return orig_est(inst, K, cp, cR, fixture, force)

    def refine(self, agent, part, height=0.36, force=None):
        _LAST.pop("est", None)
        st = yield from orig_refine(self, agent, part, height, force)
        if "est" in _LAST and st is not part:
            lab, cp, cR, q = _LAST["look"]
            inst, K, fixture, force_ = _LAST["est"]
            t = sim.truth(ENV[0])
            REC.append(dict(task=ENV[0].spec.task_id, lab=lab.astype(np.uint8), cp=cp, cR=cR, K=K, q=q,
                            mask=inst["mask"], cls=inst["cls"], fixture=fixture, force=force_,
                            heur=(st.part_id, st.pos.copy(), st.rot.copy(), dict(st.extra)),
                            truth=t))
        return st

    orig_rfix = PC.Perceiver.refine_fixture

    def rfix(self, agent, fixture, *a, **k):
        f2 = yield from orig_rfix(self, agent, fixture, *a, **k)
        lab, cp, cR, q = _LAST["look"]
        FIX.append(dict(task=ENV[0].spec.task_id, lab=lab.astype(np.uint8), cp=cp, cR=cR, K=self.robot.K_wrist, q=q,
                        before=tuple(fixture), after=tuple(f2), truth=sim.truth(ENV[0])["fixture"],
                        seats={k_: (np.array(v.xy, float), v.kind) for k_, v in ENV[0].seats.items()}))
        return f2

    PC.Perceiver.refine_fixture = rfix
    PC.Perceiver.look = look
    PC.estimate_part = est
    PC.Perceiver._refine = refine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="")
    ap.add_argument("--bdata", default=str(Path(__file__).resolve().parents[2] / "B_data"))
    ap.add_argument("--segnet", default="data/segnet_v1.safetensors,segnet_v3.safetensors")
    a = ap.parse_args()
    install()
    env = sim.make(a.task)
    if a.profile:
        from rc_engine.tasks import variation
        variation.load_eval_profile("/home/termvato/VatoLabs/reality-check-hack/tracks/D_eval")
        env.profile = a.profile
    ENV[0] = env
    from rcpolicy.agent import Agent
    from rcpolicy.robot import Robot
    from rcpolicy.segnet import DualSegmenter, Segmenter
    from rcpolicy.twin import Twin
    robot = Robot(str(sim.ASSETS))
    s1, s2 = a.segnet.split(",")
    segm = DualSegmenter(Segmenter(s1), Segmenter(os.path.join(os.path.dirname(s1), s2)))
    perc = PC.Perceiver(robot, segm, log=lambda *x, **k: None)
    agent = Agent(robot, perc, log=lambda *x, **k: None)
    agent.twin = Twin(str(sim.ENGINE), a.bdata, log=lambda *x, **k: None)
    for seed in run.parse_seeds(a.seeds):
        n0 = len(REC)
        res, steps, t_act = run.run_episode(env, agent, seed, False, None)
        for r in REC[n0:]:
            r["seed"] = seed
        print(a.task, seed, "success", bool(res.success), "score", round(res.score, 1), "q", round(res.quality or 0, 3),
              "frames", len(REC) - n0, flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(REC, f)
    with open(a.out.replace(".pkl", "_fix.pkl"), "wb") as f:
        pickle.dump(FIX, f)


if __name__ == "__main__":
    main()
