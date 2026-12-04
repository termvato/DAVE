from types import SimpleNamespace

import numpy as np
import pytest

import expert_lib as L
import experts
import skills


@pytest.mark.parametrize("tight", [False, True])
def test_lag_clearance_rejection_uses_legacy_transit(monkeypatch, tight):
    class Kinematics:
        def fk_flange(self, q):
            return q[3:], np.eye(3), q[3:]

    q0 = np.array([-2.9, -1.0, -1.5, 0.0, 0.0, 0.0])
    corner = q0 + [0, 0, 0, 0.10, 0, 0]
    end = corner + [0, 0, 0, 0, 0.10, 0]
    ctl = L.Ctl.__new__(L.Ctl)
    ctl.env = SimpleNamespace(target=q0.copy(), data=SimpleNamespace(qpos=q0.copy()))
    ctl.kin = Kinematics()
    emitted = []
    blocked = []
    fallback = []

    def step_to(q, grip=None):
        emitted.append(q.copy())
        ctl.env.target = q.copy()
        ctl.env.data.qpos = q.copy()

    def clear(q):
        if q[3] < 0.1 and q[4] > 0.001:
            blocked.append(q.copy())
            return False
        return True

    def follow(qs, *, vmax):
        assert not emitted
        fallback.append(qs)
        step_to(qs[-1])

    def corner_plan(pts, corners, check, speeds):
        return pts, [], [(c, tight) for c in corners[:1]], speeds

    monkeypatch.setattr(L, "STREAM", True)
    monkeypatch.setattr(experts, "stream_clear", lambda ctl, name: clear)
    monkeypatch.setattr(ctl, "_round_corners", corner_plan)
    monkeypatch.setattr(ctl, "step_to", step_to)
    monkeypatch.setattr(ctl, "follow", follow)

    lift = [corner]
    skills.run_transit(ctl, [("line", lift), ("joint", end)], rot_step=0.04, name="bolt")

    assert len(blocked) == (1 if tight else 2)
    assert fallback == [lift]
    # the fallback joint move is still retimed under the stream caps (0.04 rad per step here)
    wrist = [q[4] for q in emitted]
    assert wrist[0] == 0 and wrist[-1] == pytest.approx(0.1)
    assert max(np.diff(wrist)) <= 0.04 + 1e-9
