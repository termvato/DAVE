import sys, json, math
sys.path.insert(0, "/home/danb/git/DAVE-realvideo/tracks/E_real_video")
import numpy as np, mujoco
import wrist_calib as wc
E = wc.E
m = E.robot_spec().compile(); d = mujoco.MjData(m)
qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in E.ARM_JOINTS]
d.qpos[qadr] = E.HOME_Q; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
cam, t0 = m.camera(E.WRIST_CAMERA).id, m.body("tool0").id
Rt, pt = d.xmat[t0].reshape(3, 3), d.xpos[t0]
pc, Rc = d.cam_xpos[cam], d.cam_xmat[cam].reshape(3, 3)
model = (Rt.T @ (pc - pt), Rt.T @ Rc)
fit = json.load(open("/home/danb/git/DAVE-realvideo/dataset_check/wrist_camera/fit.json"))["C camera corrected, nominal fixture"]["camera"]
mine = (Rt.T @ (pc + Rc @ np.array(fit[3:6]) - pt), Rt.T @ (Rc @ wc.rot(*fit[:3])))
a = json.load(open("/home/danb/git/DAVE-realvideo/photoreal/measured/cameras.json"))["cameras"]["wrist"]
w, x, y, z = a["quat_wxyz"]
Ra = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
aym = (np.array(a["pos"]), Ra)
def ang(R1, R2): return math.degrees(math.acos(max(-1, min(1, (np.trace(R1.T @ R2) - 1) / 2))))
np.set_printoptions(precision=4, suppress=True)
for n, (p, R) in (("sim model", model), ("mine (fit C)", mine), ("Aymeric", aym)):
    print(f"{n:14s} pos in tool0 (mm) {np.round(p * 1000, 1)}  view direction {np.round(-R[:, 2], 3)}  image-up {np.round(R[:, 1], 3)}")
for (n1, c1), (n2, c2) in ((("model", model), ("mine", mine)), (("model", model), ("Aymeric", aym)), (("mine", mine), ("Aymeric", aym))):
    print(f"{n1} vs {n2}: position differs {np.linalg.norm(c1[0] - c2[0]) * 1000:.1f} mm {np.round((c2[0] - c1[0]) * 1000, 1)}, orientation differs {ang(c1[1], c2[1]):.2f} deg")
# what each camera predicts for the fixture at home: project the nominal fixture centre
P = np.array([wc.NOMINAL[0], wc.NOMINAL[1], wc.TABLE_Z + 0.115])
fy = 0.5 * 360 / math.tan(math.radians(61.1) / 2)
for n, (p, R), f in (("sim model", model, fy), ("mine", mine, fy * math.exp(fit[6])), ("Aymeric", aym, 0.5 * 360 / math.tan(math.radians(a["fovy"]) / 2))):
    pw, Rw = pt + Rt @ p, Rt @ R
    c = (P - pw) @ Rw; print(f"  {n:10s} fixture block-top centre at home projects to pixel ({f * c[0] / -c[2] + 320:.0f}, {-f * c[1] / -c[2] + 180:.0f})")
