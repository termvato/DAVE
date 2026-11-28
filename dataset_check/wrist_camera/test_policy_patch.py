import sys, json, glob, math
sys.path.insert(0, sys.argv[3])  # a checkout of branch dan/real-wrist-camera
import numpy as np, cv2
from rcpolicy import geometry as G, perception as P
from rcpolicy.robot import Robot, REAL_GRIPPER_START_MAX
robot = Robot(sys.argv[2])
rows = json.load(open(sys.argv[1] + "/rows.json"))
res = {False: [], True: []}
for shot in sorted(glob.glob(sys.argv[1] + "/ep*_f*.jpg")):
    if "overlay" in shot: continue
    e, k = int(shot.split("/ep")[-1][:3]), int(shot.split("_f")[-1][:3])
    r = next((x for x in rows if x["ep"] == e and x["frame"] == k), None)
    if r is None: continue
    img = cv2.cvtColor(cv2.imread(shot), cv2.COLOR_BGR2RGB)
    valid = np.ones(img.shape[:2], np.uint8); valid[250:] = 0   # fingers
    for real in (False, True):
        robot.set_real_camera(real)
        cp, cR = robot.wrist_cam(np.array(r["q"]))
        fx, iou = P.fit_fixture(img, robot.K_wrist, cp, cR, valid=valid)
        if fx is not None:
            res[real].append((e, k, (fx[0] - G.NOMINAL[0]) * 1000, (fx[1] - G.NOMINAL[1]) * 1000, math.degrees(fx[2] - G.NOMINAL[2]), iou))
for real in (False, True):
    a = np.array(res[real]); home = a[:, 1] == 0
    for name, sel in (("home frames (f000)", home), ("mid-episode frames (f060, f120)", ~home)):
        b = a[sel]
        if len(b): print(f"{'REAL camera ' if real else 'model camera'} | {name}: n={len(b)}  dx median {np.median(b[:,2]):+.1f} mm  dy median {np.median(b[:,3]):+.1f} mm  |yaw| median {np.median(np.abs(b[:,4])):.2f} deg  IoU median {np.median(b[:,5]):.3f}  within 10 mm: {int(((np.abs(b[:,2])<=10)&(np.abs(b[:,3])<=10)).sum())}/{len(b)}")
# detection logic, exercised through the agent's own start code
from rcpolicy.agent import Agent
class FakePerc: pass
ag = Agent.__new__(Agent); ag.robot = robot; ag.log = lambda m: None
class M:
    def reset(self): pass
ag.motion = M(); ag._safe_script = lambda obs: iter(())
for label, obs, want in (("sim start, gripper 0.997", {"episode_id": "a", "step": 0, "proprio": {"gripper": 0.9968}}, False),
                         ("real start, gripper 0.80", {"episode_id": "b", "step": 0, "proprio": {"gripper": 0.8018}}, True),
                         ("mid-episode restart, gripper 0.30", {"episode_id": "c", "step": 240, "proprio": {"gripper": 0.30}}, False),
                         ("step 0 but gripper closed 0.05", {"episode_id": "d", "step": 0, "proprio": {"gripper": 0.05}}, False),
                         ("sim start again after a real one", {"episode_id": "e", "step": 0, "proprio": {"gripper": 0.9968}}, False)):
    ag._start(obs); print(f"detect: {label:40s} -> real_cam={robot.real_cam}  {'OK' if robot.real_cam == want else 'WRONG'}")
