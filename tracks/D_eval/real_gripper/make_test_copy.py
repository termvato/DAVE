"""Test copies of a candidate (never staged): forced switches in simulator mode, or real-arm mode forced.
  make_test_copy.py SRC DST on LAG      all real-gripper switches on, delay tolerance LAG forced in simulator mode
  make_test_copy.py SRC DST real        the real-arm start window widened so every episode runs in real-arm mode
"""
import ast
import pathlib
import shutil
import sys

src, dst, mode = sys.argv[1:4]
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
B = pathlib.Path(dst) / "rcpolicy"


def sub(path, old, new):
    s = (B / path).read_text()
    assert s.count(old) == 1, (path, old, s.count(old))
    s = s.replace(old, new)
    ast.parse(s)
    (B / path).write_text(s)


if mode == "on":
    lag = sys.argv[4]
    sub("policy.py", "'RCP_SETTLE_WAIT': '1'", "'RCP_SETTLE_WAIT': '1', 'RCP_REALGRIP': '1', 'RCP_REALCLOSE': '12', 'RCP_REALOPEN': '8', 'RCP_LAGTOL': '%s'" % lag)
    sub("agent.py", "        _lagset = os.environ.get('RCP_LAGTOL', '0') if real else '0'\n", "        _lagset = os.environ.get('RCP_LAGTOL', '0')\n")
    sub("agent.py", "getattr(self, '_configured_reading_lag', 0) if self.robot.real_cam else 0", "getattr(self, '_configured_reading_lag', 0)")
elif mode == "real":
    sub("robot.py", "REAL_GRIPPER_START_MAX = 0.9\n", "REAL_GRIPPER_START_MAX = 9.9\n")
elif mode == "modelcam":
    # real-arm mode keeps the SIMULATOR's wrist camera (intrinsics and pose): for rehearsals of real-arm mode in the simulator
    sub("robot.py", "        self.K_wrist = (self._K_real if self.real_cam else self._K_model).copy()\n", "        self.K_wrist = self._K_model.copy()\n")
    sub("robot.py", "        if self.real_cam:\n            _m = self.data.xmat[self._tool0].reshape(3, 3)\n", "        if False:\n            _m = self.data.xmat[self._tool0].reshape(3, 3)\n")
print(dst, "made from", src, "mode", mode, *sys.argv[4:])
