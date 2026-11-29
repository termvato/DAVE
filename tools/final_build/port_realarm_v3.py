"""Apply the whole real-arm stack to a published (scrambled) package tree in one go.

  python port_realarm_all.py TREE [--retimer] [--cue] [--no-contrast] [--no-nut30]

Local names in the scrambled tree change from build to build, so every anchor that contains one is found by pattern
and the new code is written with the names found. Every edit asserts that its anchor exists exactly as many times as
expected; nothing is half applied (the tree is only written if all edits were found).

What goes in (each real-arm only, through the real-arm switch list, unless said):
  delay tolerance (PR 79) + its interaction fix with the gripper patch         RCP_LAGTOL=2
  real gripper reading and speed (incoming 52 + 54), wait cap 28                RCP_REALGRIP=1
  close and open holds for the real fingers (57)                                RCP_REALCLOSE=12, RCP_REALOPEN=8
  look hold: settle on the joints, then hold (60)                               RCP_REALLOOK=3
  tray release height (62)                                                      RCP_TRAYDROP=0.02
  every nut is the M30 nut (incoming 58)                                        RCP_REALNUT30=1
  contrast rule against the phantom (incoming 61)                               RCP_REALCONTRAST=15
  simulator retimer off on the arm                                              RCP_RETIME=0
  --retimer: the retimer package (simulator: bolt_to_tray and task id 2, standing-tray exemption)
  --cue: second real-arm cue from the first joint reading (incoming 55), RCP_REALQ0=1 in the BUILD DEFAULTS
"""
import ast
import pathlib
import re
import sys

tree = pathlib.Path(sys.argv[1])
opts = set(sys.argv[2:])
B = tree / "rcpolicy"
files = {}


def get(rel):
    if rel not in files:
        files[rel] = (B / rel).read_text()
    return files[rel]


def sub(rel, old, new, count=1):
    s = get(rel)
    assert s.count(old) == count, (rel, old[:80], s.count(old))
    files[rel] = s.replace(old, new)


def rsub(rel, pattern, repl, count=1):
    s = get(rel)
    found = re.findall(pattern, s, flags=re.M)
    assert len(found) == count, (rel, pattern[:80], len(found))
    files[rel] = re.sub(pattern, repl, s, flags=re.M)
    return found


# ---------------------------------------------------------------- agent.py: switch lists
extra = "+RCP_RETIME=0+RCP_LAGTOL=2+RCP_REALGRIP=1+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=3+RCP_TRAYDROP=0.02"
if "--no-nut30" not in opts:
    extra += "+RCP_REALNUT30=1"
if "--no-contrast" not in opts:
    extra += "+RCP_REALCONTRAST=15"
m = re.search(r"^    REAL_FLAGS_DEFAULT = '([^']*)'$", get("agent.py"), flags=re.M)
assert m, "REAL_FLAGS_DEFAULT not found"
assert "RCP_LAGTOL" not in m.group(1), "the real-arm stack is already in this tree"
have = {kv.split("=")[0] for kv in m.group(1).split("+")}
extra = "".join("+" + kv for kv in extra.strip("+").split("+") if kv.split("=")[0] not in have)
sub("agent.py", m.group(0), f"    REAL_FLAGS_DEFAULT = '{m.group(1)}{extra}'")
if "--retimer" in opts:
    m = re.search(r"^    TASK_FLAGS_DEFAULT = '([^']*)'$", get("agent.py"), flags=re.M)
    assert m and "RCP_RETIME" not in m.group(1), "task map missing or already has the retimer"
    sub("agent.py", m.group(0), f"    TASK_FLAGS_DEFAULT = '{m.group(1)};bolt_to_tray:RCP_RETIME=1;2:RCP_RETIME=1'")
    sub("agent.py", "(not all((sg == 'tray' for _n, sg in plan.get('goals') or [])))",
        "(not all((sg in ('tray', 'tray:standing') for _n, sg in plan.get('goals') or [])))", count=2)

# ---------------------------------------------------------------- agent.py: delay tolerance (PR 79)
log_line = "            self.log(f'[agent] real arm switches {os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT)}')\n"
sub("agent.py", log_line, log_line
    + "        _lagset = os.environ.get('RCP_LAGTOL', '0') if real else '0'\n"
    + "        self._configured_reading_lag = {'1': 1, '2': 2, '3': 3}.get(_lagset, 0)\n")
anchor = "        self.gen = self._safe_script(obs)\n        self._primed = False\n"
sub("agent.py", anchor, anchor
    + "\n    @property\n    def reading_lag(self) -> int:\n"
    + "        return getattr(self, '_configured_reading_lag', 0) if self.robot.real_cam else 0\n")
sub("agent.py", "            if os.environ.get('RCP_LIVE', '0') == '1' and plan.get('goals') is not None:\n",
    "            if not self.reading_lag and os.environ.get('RCP_LIVE', '0') == '1' and plan.get('goals') is not None:\n")

# ---------------------------------------------------------------- agent.py: replay loop (gripper patch + lag check)
loop = re.search(
    r"                yield chunk\n                i \+= n\n                obs = \(yield _b\)\n"
    r"                q = np\.array\(obs\['proprio'\]\['joint_pos'\]\)\n                g = obs\['proprio'\]\['gripper'\]\n"
    r"                (\w+), (\w+), (\w+) = pred\[i - 1\]\n"
    r"                (\w+) = 0\.06 if i in checks else 0\.1\n"
    r"                (\w+) = 0\.025 if guard\[i - 1\] else 0\.08\n"
    r"((?:                if i in checks and .*RCP_NUTTRAY_TOL.*\n(?:                    .*\n)+)?)"
    r"                if abs\(g - \2\) > \4 or np\.max\(np\.abs\(q - \1\)\) > \5:\n", get("agent.py"))
assert loop, "replay loop not found"
QP, GP, TP, TG, TQ, NUTBLK = loop.groups()
new_loop = (
    "                yield chunk\n"
    "                i += n\n"
    "                _rgwas = obs\n"
    "                _rgany = False\n"
    "                obs = (yield _b)\n"
    "                q = np.array(obs['proprio']['joint_pos'])\n"
    "                g = obs['proprio']['gripper']\n"
    "                if os.environ.get('RCP_REALGRIP', '0') == '1':\n"
    "                    _rgw, _rgc, _rgn = (_rgwas['proprio']['gripper'], chunk[-1][1], 0)\n"
    "                    while i in checks and _rgn < 28 and (abs(g - _rgw) > 0.005):\n"
    "                        _rgw, _rgn = (g, _rgn + 2)\n"
    "                        yield self.motion.hold(2, grip=_rgc)\n"
    "                        obs = (yield _b)\n"
    "                        q = np.array(obs['proprio']['joint_pos'])\n"
    "                        g = obs['proprio']['gripper']\n"
    "                    _rgraw, _rgtw = (g, pred[i - 1][1])\n"
    "                    _rgfirm = i in checks and abs(g - _rgw) <= 0.005 and (g - _rgc > 0.03)\n"
    "                    g = GR.either_scale(g, _rgc, _rgtw)\n"
    "                    if _rgc < 0.05 and _rgraw - _rgc <= 0.03 and (_rgtw < 0.12):\n"
    "                        _rgany = True\n"
    "                    if i == n:\n"
    "                        self._g_plan0 = _rgwas['proprio']['gripper']\n"
    "                    if i not in checks:\n"
    "                        _rgcm = [getattr(self, '_g_plan0', _rgwas['proprio']['gripper'])] + [a_[1] for a_ in acts[:i]]\n"
    "                        _rgj = next((k_ for k_ in range(i, max(0, i - 40), -1) if abs(_rgcm[k_] - _rgcm[k_ - 1]) > 0.02), None)\n"
    "                        if _rgj is not None and i - _rgj + 1 < abs(_rgcm[_rgj] - _rgcm[_rgj - 1]) / 0.04 + 4:\n"
    "                            g = _rgtw\n"
    "                            _rgany = True\n"
    "                    if _rgfirm and plan.get('goals') and all((sg == 'tray' for _n, sg in plan['goals'])):\n"
    "                        g = _rgtw\n"
    "                        _rgany = True\n"
    "                        self.log(f'[agent] tray goal: any firm grasp will do (gripper reads {_rgraw:.3f}, twin {_rgtw:.3f})')\n"
    "                    if i in checks:\n"
    "                        self.log(f'[agent] grasp check at plan step {i}: gripper reads {_rgraw:.3f}, taken as {g:.3f} (twin {_rgtw:.3f}), waited {_rgn} steps')\n"
    f"                {QP}, {GP}, {TP} = pred[i - 1]\n"
    f"                {TG} = 0.06 if i in checks else 0.1\n"
    f"                {TQ} = 0.025 if guard[i - 1] else 0.08\n"
    + NUTBLK +
    f"                _lagm = abs(g - {GP}) > {TG} or np.max(np.abs(q - {QP})) > {TQ}\n"
    "                if _lagm and self.reading_lag:\n"
    "                    from .lag_reading import matching_age\n"
    "                    _lage = pred[max(0, i - 1 - self.reading_lag):i - 1]\n"
    f"                    _lagm = matching_age(_lage, q, g, {TQ}, float('inf') if _rgany else {TG}) is None\n"
    "                if _lagm:\n")
sub("agent.py", loop.group(0), new_loop)
for name in ("_rgwas", "_rgany", "_rgw", "_rgc", "_rgn", "_rgraw", "_rgtw", "_rgfirm", "_rgcm", "_rgj", "_lagm", "_lage", "_lagset", "_lk"):
    assert not re.search(r"\b%s\b" % name, (B / "agent.py").read_text()), f"name clash: {name}"

# ---------------------------------------------------------------- agent.py: grasp routine, looks, own picks
old = ("        g = obs['proprio']['gripper']\n"
       "        self.log(f'[agent] grasp {part.name}: gripper {g:.3f} (expect gap {width * 1000:.0f} mm)')\n")
sub("agent.py", old, "        g = obs['proprio']['gripper']\n"
    "        if os.environ.get('RCP_REALGRIP', '0') == '1':\n"
    "            g = GR.either_scale(g, 0.0, GR.opening_for_gap(width))\n"
    "        self.log(f'[agent] grasp {part.name}: gripper {g:.3f} (expect gap {width * 1000:.0f} mm)')\n")
sub("agent.py", "    def wait_obs(self):\n        obs = (yield _b)\n        return obs\n",
    "    def wait_obs(self):\n"
    "        _lk = int(os.environ.get('RCP_REALLOOK', '0') or 0)\n"
    "        if _lk > 0:\n"
    "            yield from self.settle(max_steps=16, tol=0.002)\n"
    "            yield self.motion.hold(_lk)\n"
    "        obs = (yield _b)\n"
    "        return obs\n")
sub("agent.py", "        yield self.motion.hold(8, grip=0.0)\n",
    "        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)\n", count=3)
sub("agent.py", "        yield self.motion.hold(6, grip=1.0)\n",
    "        yield self.motion.hold(max(6, int(os.environ.get('RCP_REALOPEN', '0') or 0)), grip=1.0)\n")
assert "from . import gripper as GR" in get("agent.py")

# ---------------------------------------------------------------- gripper.py, twin.py, lag_reading.py
assert "def opening_for_gap" in get("gripper.py") and "either_scale" not in get("gripper.py")
sub("gripper.py", "def depth_for_gap(gap: float) -> float:\n",
    "def real_to_twin(g: float, cmd: float, k: float=0.1494) -> float:\n"
    "    if g - cmd > 0.03 or cmd < 0.05:\n"
    "        return 0.064 + g * k / 0.157\n"
    "    return g\n\n"
    "def either_scale(g: float, cmd: float, pred: float) -> float:\n"
    "    if cmd < 0.05 and g - cmd <= 0.03 and (pred < 0.12):\n"
    "        return pred\n"
    "    alt = real_to_twin(g, cmd)\n"
    "    return alt if abs(alt - pred) < abs(g - pred) else g\n\n"
    "def depth_for_gap(gap: float) -> float:\n")
tw = re.search(r"                (\w+) = float\(obs\['proprio'\]\['gripper'\]\)\n                (\w+) = float\((\w+)\.obs\.gripper\)\n", get("twin.py"))
assert tw and get("twin.py").count(tw.group(0)) == 1, "twin live loop not found"
assert "def step(action):" in get("twin.py") and re.search(r"^import os$", get("twin.py"), flags=re.M)
sub("twin.py", tw.group(0), tw.group(0)
    + "                if os.environ.get('RCP_REALGRIP', '0') == '1':\n"
    + "                    from .gripper import either_scale\n"
    + f"                    {tw.group(1)} = either_scale({tw.group(1)}, float(action.gripper), {tw.group(2)})\n")
assert not (B / "lag_reading.py").exists()
files["lag_reading.py"] = ("import numpy as np\n\n"
                           "def matching_age(samples, q, grip, joint_tolerance, grip_tolerance):\n"
                           "    for age, (earlier_q, earlier_grip, _) in enumerate(reversed(samples), start=1):\n"
                           "        if abs(grip - earlier_grip) <= grip_tolerance and np.max(np.abs(q - earlier_q)) <= joint_tolerance:\n"
                           "            return age\n"
                           "    return None\n")

# ---------------------------------------------------------------- expert: holds and tray release height
assert not re.search(r"\b_real_hold\b|\b_real_extra\b", get("bexpert/experts.py")) and re.search(r"^import os$", get("bexpert/experts.py"), flags=re.M)
sub("bexpert/experts.py", "def release(ctl: Ctl, width_open: float=0.6) -> None:\n    ctl.hold(P.open_steps, grip=width_open)\n",
    "def _real_extra(key: str) -> float:\n"
    "    try:\n"
    "        return max(0.0, float(os.environ.get(key, '0') or 0))\n"
    "    except ValueError:\n"
    "        return 0.0\n\n"
    "def _real_hold(key: str, base: int) -> int:\n"
    "    try:\n"
    "        return max(int(base), int(os.environ.get(key, '0') or 0))\n"
    "    except ValueError:\n"
    "        return int(base)\n\n"
    "def release(ctl: Ctl, width_open: float=0.6) -> None:\n    ctl.hold(_real_hold('RCP_REALOPEN', P.open_steps), grip=width_open)\n")
sub("bexpert/experts.py", "    else:\n        ctl.hold(P.close_steps, grip=0.0)\n",
    "    else:\n        ctl.hold(_real_hold('RCP_REALCLOSE', P.close_steps), grip=0.0)\n")
rsub("bexpert/experts.py", r"^(        drop = 0\.008\n)(    \w+ = \w+\n    if part\.shape == 'bolt':\n)", r"\1    drop += _real_extra('RCP_TRAYDROP')\n\2")
sub("bexpert/skills.py", "    ctl.hold(X.P.close_steps, grip=0.0)\n", "    ctl.hold(X._real_hold('RCP_REALCLOSE', X.P.close_steps), grip=0.0)\n")
sub("bexpert/skills.py", "    ctl.hold(X.P.open_steps, grip=g_final)\n", "    ctl.hold(X._real_hold('RCP_REALOPEN', X.P.open_steps), grip=g_final)\n")

# ---------------------------------------------------------------- perception: nut size (58) and contrast rule (61)
if "--no-nut30" not in opts:
    rsub("perception.py", r"^(            inst\['cls'\] = 'nut_m24' if lo < \w+ else 'nut_m30' if lo < \w+ else 'nut_m36'\n)(    return insts\n)",
         r"\1    if os.environ.get('RCP_REALNUT30', '0') == '1':\n        for inst in insts:\n            if inst['cls'] in ('nut_m24', 'nut_m36'):\n                inst['cls'] = 'nut_m30'\n\2")
    rsub("perception.py", r"^(                if (\w+) != part\.part_id and abs\(errs\[\2\]\) < 2\.5 and \(abs\(cur\) > 4\.0\)):\n",
         r"\1 and (os.environ.get('RCP_REALNUT30', '0') != '1'):\n")
if "--no-contrast" not in opts:
    ct = re.search(r"    sat, (\w+) = \(float\(hsv_img\[\.\.\., 1\]\[m\]\.mean\(\)\), float\(hsv_img\[\.\.\., 2\]\[m\]\.mean\(\)\)\)\n"
                   r"    if sat >= \w+ or not \w+\[0\] < \1 < \w+\[1\]:\n        return False\n", get("perception.py"))
    assert ct and get("perception.py").count(ct.group(0)) == 1, "real-arm blob filter not found"
    assert re.search(r"^import cv2$", get("perception.py"), flags=re.M)
    sub("perception.py", ct.group(0), ct.group(0)
        + "    _ct = float(os.environ.get('RCP_REALCONTRAST', '0') or 0)\n"
        + "    if _ct > 0:\n"
        + "        _rg = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~m\n"
        + "        _vv = hsv_img[..., 2].astype(float)\n"
        + f"        if _rg.any() and {ct.group(1)} - float(_vv[_rg].mean()) < _ct and float(_vv[m].std()) < 45.0:\n"
        + "            return False\n")

# ---------------------------------------------------------------- second real-arm cue (55), on by default
if "--cue" in opts:
    det = re.search(r"        real = obs\.get\('step', 0\) == 0 and 0\.5 < (\w+) < REAL_GRIPPER_START_MAX\n", get("agent.py"))
    assert det and get("agent.py").count(det.group(0)) == 1
    sub("agent.py", det.group(0), det.group(0)
        + "        if not real and obs.get('step', 0) == 0 and (os.environ.get('RCP_REALQ0', '0') == '1'):\n"
        + "            try:\n"
        + "                from .robot import SIM_START_Q, SIM_START_V\n"
        + "                _q0d = float(np.max(np.abs(np.asarray(obs['proprio']['joint_pos'], float) - np.asarray(SIM_START_Q))))\n"
        + "                _v0d = float(np.max(np.abs(np.asarray(obs['proprio'].get('joint_vel', SIM_START_V), float) - np.asarray(SIM_START_V))))\n"
        + "                if _q0d < 0.05 and (_q0d > 3e-06 or _v0d > 0.0002):\n"
        + "                    real = True\n"
        + "                    self.log(f'[agent] real arm (first joint reading {_q0d:.2e} rad, velocity {_v0d:.2e} rad/s off the simulator start)')\n"
        + "            except Exception:\n"
        + "                pass\n")
    sub("robot.py", "REAL_GRIPPER_START_MAX = 0.9\n",
        "REAL_GRIPPER_START_MAX = 0.9\n"
        "SIM_START_Q = (-2.9320279878138145, -1.2789594204432009, -2.0761594414730618, -1.3655259247614349, 1.5704740055981032, 0.615173306957949)\n"
        "SIM_START_V = (4.56633460620384e-07, 4.05467657752886e-06, 1.5701697281936178e-05, 6.805549742961927e-06, 1.1893476546056227e-07, -3.04591202161808e-09)\n")
    sub("policy.py", "'RCP_SETTLE_WAIT': '1'", "'RCP_SETTLE_WAIT': '1', 'RCP_REALQ0': '1'")

for rel, text in files.items():
    ast.parse(text)
for rel, text in files.items():
    (B / rel).write_text(text)
print(f"{tree.name}: real-arm stack applied ({', '.join(sorted(opts)) or 'no options'}); files: {', '.join(sorted(files))}")
print("   replay loop names found:", QP, GP, TP, TG, TQ)
m = re.search(r"^    REAL_FLAGS_DEFAULT = '([^']*)'$", files["agent.py"], flags=re.M)
print("   real-arm list:", m.group(1))
