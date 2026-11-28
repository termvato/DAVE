"""uv run -q --no-project --with pytest --with numpy --with mujoco==4.0.1 --with pillow pytest -q tracks/D_eval/test_noisy_engine.py"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "reality-check-contestant-pack" / "reality-check-practice" / "engine")]

import noisy_engine  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks import tabletop as T  # noqa: E402

TASK = "bolt_and_nut_to_fixture"
ALL = {"home_deg": 1.0, "mass": 0.2, "friction": 0.2, "pad_friction": 0.2, "wrist_cam_m": 0.003, "wrist_cam_deg": 1.0}
PLAIN_RESET = T.TabletopEnv.reset


def rollout(env: T.TabletopEnv, seed: int) -> list:
    """Reset and three steps: proprio of every observation and a hash of the wrist picture."""
    obs = [env.reset(seed)]
    for _ in range(3):
        obs.append(env.step(JointDelta(values=np.full(6, 0.01), gripper=1.0)).obs)
    return [(o.joint_pos.tolist(), o.joint_vel.tolist(), o.gripper, o.ee_pos.tolist(),
             hashlib.sha256(np.ascontiguousarray(o.images["wrist"]).tobytes()).hexdigest()) for o in obs]


def quantities(env: T.TabletopEnv, start_q: np.ndarray) -> dict[str, np.ndarray]:
    m = env.model
    part = env.part_body["small_bolt"]
    hit = m.geom("part_small_bolt_hit_0").id
    cam = m.camera("wrist").id
    return {"home_deg": start_q.copy(), "target": env.target.copy(), "mass": m.body_mass[[part]].copy(),
            "inertia": m.body_inertia[part].copy(), "friction": m.geom_friction[hit].copy(),
            "pad_friction": m.geom_friction[m.geom("gripper/left_pad1").id].copy(),
            "wrist_cam_m": m.cam_pos[cam].copy(), "wrist_cam_deg": m.cam_quat[cam].copy()}


@pytest.fixture(scope="module")
def plain() -> list:
    assert T.TabletopEnv.reset is PLAIN_RESET
    return rollout(T.TabletopEnv(TASK), 123)


@pytest.mark.parametrize("env_value", [None, '{"level": 0, "mass": 0.2}', '{"level": 2}'])
def test_no_noise_leaves_engine_untouched(plain: list, monkeypatch: pytest.MonkeyPatch, env_value: str | None) -> None:
    """Unset, level 0 or no parameter: the engine is not patched and plays the same episode."""
    if env_value is None:
        monkeypatch.delenv("DAVE_ENGINE_NOISE", raising=False)
    else:
        monkeypatch.setenv("DAVE_ENGINE_NOISE", env_value)
    noisy_engine.install()
    assert T.TabletopEnv.reset is PLAIN_RESET
    assert rollout(T.TabletopEnv(TASK), 123) == plain


@pytest.fixture(scope="module")
def noisy_env(plain: list) -> T.TabletopEnv:
    noisy_engine.patch()
    return T.TabletopEnv(TASK)


@pytest.mark.parametrize("key", sorted(ALL))
def test_noise_is_per_seed_and_restored(noisy_env: T.TabletopEnv, plain: list, key: str) -> None:
    def start(seed: int, noise: dict) -> dict[str, np.ndarray]:
        noisy_engine.NOISE = noise
        return quantities(noisy_env, noisy_env.reset(seed).joint_pos)

    nominal = start(123, {})
    a, b, other = start(123, {key: ALL[key]}), start(123, {key: ALL[key]}), start(124, {key: ALL[key]})
    assert not np.allclose(a[key], nominal[key], rtol=0, atol=1e-6)
    assert np.array_equal(a[key], b[key])
    assert not np.allclose(a[key], other[key], rtol=0, atol=1e-6)
    for name in set(ALL) - {key, "home_deg"}:  # only the requested parameter moves
        assert np.array_equal(a[name], nominal[name]), name
    if key == "mass":  # inertia scales with the mass
        assert np.allclose(a["inertia"] / nominal["inertia"], a["mass"] / nominal["mass"])
    if key == "home_deg":  # the tracked target starts at the perturbed pose
        assert np.allclose(a["target"], a["home_deg"], atol=2e-3)
        assert np.abs(a["home_deg"] - nominal["home_deg"]).max() < np.radians(5)
    noisy_engine.NOISE = {}
    assert rollout(noisy_env, 123) == plain  # nothing left over from the noisy resets


PUBLIC_JSON = Path(T.__file__).parents[1] / "assets" / "tasks"


@pytest.mark.parametrize("path,target,grows", [
    (PUBLIC_JSON / "bolt_and_nut_to_fixture.json", 0.06, True),   # only the nut has room, and only along x
    (PUBLIC_JSON / "bolt_to_tray.json", 0.06, False),             # already at the engine's 6 cm limit
    (HERE / "packs_hard" / "packs" / "hd_two_bolts.json", 0.06, True),
    (HERE / "packs_hard" / "packs" / "hd_two_bolts.json", 0.03, True),
])
def test_spawn_spread_widens_within_engine_layout_rules(path: Path, target: float, grows: bool) -> None:
    import json

    entry = json.loads(path.read_text())
    grew = False
    for scene in entry.get("variants") or [entry]:
        full = {**{k: v for k, v in entry.items() if k != "variants"}, **scene}
        wide = noisy_engine.widen_spawns(full, target, lambda e: T.TableTask.from_json(e, default_visibility="public"))
        before = [p["spawn"].get("jitter", [0.01, 0.01]) for p in full["parts"]]
        after = [p["spawn"]["jitter"] for p in wide["parts"]]
        assert all(b <= a <= max(b, target) + 1e-12 for bs, as_ in zip(before, after) for b, a in zip(bs, as_))
        grew = grew or any(a > b for bs, as_ in zip(before, after) for b, a in zip(bs, as_))
        T.TableTask.from_json(wide, default_visibility="public")  # the engine accepts the widened layout
    assert grew == grows


@pytest.mark.parametrize("bad", ['{"scale": 0.01}', '{"gravity": 1}', '{"mass": -1}', '{"spawn_m": 0.1}'])
def test_bad_request_raises(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("DAVE_ENGINE_NOISE", bad)
    with pytest.raises(ValueError):
        noisy_engine.read_noise()
