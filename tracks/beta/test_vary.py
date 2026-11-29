"""uv run -q --no-project --with pytest --with numpy --with mujoco==4.0.1 --with pillow pytest -q tracks/beta/test_vary.py

The tests run in file order on purpose: the engine patches are process-wide, so the plain engine is measured first
and the one irreversible patch (wider part positions) comes last."""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "reality-check-contestant-pack" / "reality-check-practice" / "engine")]

import vary  # noqa: E402
from rc_engine import episode as E  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks import tabletop as T  # noqa: E402
from rc_engine.tasks import variation as engine_variation  # noqa: E402

TASK = "bolt_and_nut_to_fixture"
PUBLIC_JSON = Path(T.__file__).parents[1] / "assets" / "tasks"
HARD = HERE.parent / "D_eval" / "packs_hard" / "packs"
PLAIN_RESET = T.TabletopEnv.reset
PHYSICAL = {"home_deg": 1.0, "mass": 0.2, "friction": 0.2, "pad_friction": 0.2, "wrist_cam_m": 0.003, "wrist_cam_deg": 1.0}


def rollout(env: T.TabletopEnv, seed: int) -> list:
    """Reset and three steps: proprio of every observation and a hash of the wrist picture."""
    obs = [env.reset(seed)]
    for _ in range(3):
        obs.append(env.step(JointDelta(values=np.full(6, 0.01), gripper=1.0)).obs)
    return [(o.joint_pos.tolist(), o.joint_vel.tolist(), o.gripper, o.ee_pos.tolist(),
             hashlib.sha256(np.ascontiguousarray(o.images["wrist"]).tobytes()).hexdigest()) for o in obs]


def quantities(env: T.TabletopEnv, start_q: np.ndarray) -> dict[str, np.ndarray]:
    m = env.model
    part, cam = env.part_body["small_bolt"], m.camera("wrist").id
    return {"home_deg": start_q.copy(), "target": env.target.copy(), "mass": m.body_mass[[part]].copy(),
            "inertia": m.body_inertia[part].copy(), "friction": m.geom_friction[m.geom("part_small_bolt_hit_0").id].copy(),
            "pad_friction": m.geom_friction[m.geom("gripper/left_pad1").id].copy(),
            "wrist_cam_m": m.cam_pos[cam].copy(), "wrist_cam_deg": m.cam_quat[cam].copy()}


@pytest.fixture(scope="module")
def plain() -> list:
    assert T.TabletopEnv.reset is PLAIN_RESET
    return rollout(T.TabletopEnv(TASK), 123)


@pytest.fixture(scope="module")
def env(plain: list) -> T.TabletopEnv:
    return T.TabletopEnv(TASK)


# ---------------------------------------------------------------------------------------------------- settings file
def test_settings_file_is_consistent() -> None:
    for key, axis in vary.AXES.items():
        assert {"sd", "max", "where", "scaled", "label", "basis"} <= set(axis), key
        assert axis["where"] in ("wire", "engine", "expert"), key
        assert axis.get("min", 0) <= axis["sd"] <= axis["max"], key
    for name, preset in vary.PRESETS.items():
        assert set(preset) <= set(vary.AXES), name
    assert vary.PRESETS["judged"] == {}
    assert all(v == vary.AXES[k]["sd"] for k, v in vary.PRESETS["realistic"].items())
    engine_variation.Profile.from_json(vary.WIDE)  # the engine accepts our wider profile


@pytest.mark.parametrize("cfg,error", [
    ({"gravity": 1}, ValueError), ({"pixel": 3}, ValueError), ({"mass": -1}, ValueError), ({"spawn_m": 0.1}, ValueError),
    ({"clutter_heavy": 0.2}, ValueError), ({"clutter_pile": 1}, ValueError), ({"clutter_looks": 0.7}, ValueError),
])
def test_configure_rejects_bad_settings(cfg: dict, error: type) -> None:
    before = dict(vary.CFG)
    with pytest.raises(error):
        vary.configure(cfg)
    assert vary.CFG == before


def test_clutter_sizes_needs_the_converted_parts() -> None:
    if vary.PARTS_MANIFEST.exists():
        pytest.skip("converted parts are present on this machine")
    with pytest.raises(FileNotFoundError):
        vary.configure({"clutter": 1, "clutter_sizes": 1})


# ---------------------------------------------------------------------------------------------------- plain engine
@pytest.mark.parametrize("cfg", [{}, {"mass": 0}, {"clutter": 0, "start_arm": 0.0}])
def test_nothing_set_leaves_the_engine_unwrapped(plain: list, cfg: dict) -> None:
    vary.configure(cfg)
    assert T.TabletopEnv.reset is PLAIN_RESET and vary.CFG == {}
    assert rollout(T.TabletopEnv(TASK), 123) == plain


def test_wrapped_with_nothing_set_plays_the_same_and_logs_the_scene(env: T.TabletopEnv, plain: list, tmp_path: Path) -> None:
    log = tmp_path / "v.jsonl"
    vary.configure({}, str(log))
    assert T.TabletopEnv.reset is not PLAIN_RESET
    assert rollout(env, 123) == plain
    row = json.loads(log.read_text().splitlines()[-1])
    assert row["seed"] == 123 and row["start"] == "home" and row["profile"] == "public"
    assert row["room"] in engine_variation.ROOM_NAMES and len(row["fixture"]) == 3
    assert set(row["parts"]) == {"small_bolt", "large_bolt", "nut"} and set(row["camera_shift_m"]) == {"left", "right"}
    vary.configure({})  # logging off again


# ---------------------------------------------------------------------------------------------------- engine axes
@pytest.mark.parametrize("key", sorted(PHYSICAL))
def test_physical_axis_is_per_seed_and_restored(env: T.TabletopEnv, plain: list, key: str) -> None:
    def start(seed: int, cfg: dict) -> dict[str, np.ndarray]:
        vary.configure(cfg)
        q = quantities(env, env.reset(seed).joint_pos)
        return {**q, "drawn": dict(vary.DRAWN)}

    nominal = start(123, {})
    a, b, other = start(123, {key: PHYSICAL[key]}), start(123, {key: PHYSICAL[key]}), start(124, {key: PHYSICAL[key]})
    assert not np.allclose(a[key], nominal[key], rtol=0, atol=1e-6)
    assert np.array_equal(a[key], b[key])
    assert not np.allclose(a[key], other[key], rtol=0, atol=1e-6)
    assert key in a["drawn"] and key not in nominal["drawn"]  # the draw is reported
    for name in set(PHYSICAL) - {key, "home_deg"}:  # only the requested parameter moves
        assert np.array_equal(a[name], nominal[name]), name
    if key == "mass":  # inertia scales with the mass, and the reported factor is the applied one
        assert np.allclose(a["inertia"] / nominal["inertia"], a["mass"] / nominal["mass"])
        assert np.isclose(a["drawn"]["mass"]["small_bolt"], (a["mass"] / nominal["mass"])[0], atol=1e-3)
    if key == "home_deg":  # the tracked target starts at the perturbed pose
        assert np.allclose(a["target"], a["home_deg"], atol=2e-3)
        assert np.allclose(np.degrees(a["home_deg"] - nominal["home_deg"]), a["drawn"]["home_deg"], atol=0.2)
    vary.configure({})
    assert rollout(env, 123) == plain  # nothing left over from the noisy resets


def test_fixture_colour(env: T.TabletopEnv) -> None:
    mat = env.model.material("mat_fixture_body").id
    vary.configure({})
    env.reset(5)
    cyan = env.model.mat_rgba[mat, :3].copy()
    vary.configure({"jig_colour": 1.0})
    env.reset(5)
    first = env.model.mat_rgba[mat, :3].copy()
    assert not np.allclose(first, cyan, atol=0.02) and np.allclose(first, vary.DRAWN["jig_rgb"], atol=1e-3)
    env.reset(6)
    assert not np.allclose(env.model.mat_rgba[mat, :3], first, atol=1e-3)  # another seed, another colour
    env.reset(5)
    assert np.allclose(env.model.mat_rgba[mat, :3], first)
    vary.configure({})
    env.reset(5)
    assert np.allclose(env.model.mat_rgba[mat, :3], cyan) and "jig_rgb" not in vary.DRAWN


# ---------------------------------------------------------------------------------------------------- clutter
@pytest.mark.parametrize("heavy,pile,counts", [(0.0, 0.0, range(0, 5)), (1.0, 1.0, range(5, 13))])
def test_clutter_plan(heavy: float, pile: float, counts: range) -> None:
    vary.configure({"clutter": 1, "clutter_heavy": heavy, "clutter_pile": pile})
    plans = [vary.clutter_plan(s) for s in range(40)]
    assert plans == [vary.clutter_plan(s) for s in range(40)]
    assert all(len(p["parts"]) in counts and p["heavy"] == bool(heavy) for p in plans)
    assert all(set(p["parts"]) <= set(vary.KIT_CLUTTER) and set(p["looks"]) <= {"pla"} for p in plans)  # no converted parts asked
    assert all((3 <= len(p["pile"]) <= 5 and set(p["pile"]) <= set(range(len(p["parts"])))) if pile else not p["pile"] for p in plans)
    assert len({tuple(p["parts"]) for p in plans}) > 10
    vary.configure({})


def test_clutter_looks_use_the_engine_manifest_materials() -> None:
    vary.configure({"clutter": 1, "clutter_heavy": 1.0, "clutter_looks": 1.0})
    plan = vary.clutter_plan(7)
    assert set(plan["looks"]) <= {"aluminum", "brass", "nylon", "stainless_steel"} and len(set(plan["looks"])) >= 2
    env = vary.make_env(TASK, 7)
    env.reset(7)
    grey = np.array(T.PART_LOOK["rgba"])
    pool = env.clutter_pool[len(env.task.clutter):]
    for tp, look in zip(pool, plan["looks"]):  # every clutter part wears its drawn look; the task parts stay grey
        assert np.allclose(env.model.mat_rgba[env.model.material(f"mat_{tp.name}").id], vary._looks()[look]["rgba"])
    for name in ("small_bolt", "nut"):
        assert np.allclose(env.model.mat_rgba[env.model.material(f"mat_{name}").id][:3], grey[:3], atol=0.12)
    env.close()
    vary.configure({"clutter": 1, "clutter_heavy": 1.0})
    assert set(vary.clutter_plan(7)["looks"]) == {"pla"} and vary.clutter_plan(7)["parts"] == plan["parts"]
    vary.configure({})


def test_clutter_env_places_parts_clear_of_the_task_parts() -> None:
    vary.configure({"clutter": 1, "clutter_heavy": 1.0, "clutter_pile": 1.0})
    poses = []
    for _ in range(2):
        env = vary.make_env(TASK, 7)
        env.reset(7)
        drawn = dict(vary.DRAWN)
        ours = [n for n in env.part_body if n.startswith("clutter") and int(n[7:]) >= len(env.task.clutter)]
        placed = {n: env.part_pose(n)[0] for n in ours if np.linalg.norm(env.part_pose(n)[0][:2] - np.array(drawn["fixture"][:2])) < 1.0
                  and (T.CLUTTER_REGION[0][0] - 0.05 < env.part_pose(n)[0][0] < T.CLUTTER_REGION[0][1] + 0.05)
                  and (T.CLUTTER_REGION[1][0] - 0.05 < env.part_pose(n)[0][1] < T.CLUTTER_REGION[1][1] + 0.05)}
        poses.append({n: p.round(4).tolist() for n, p in placed.items()})
        assert type(env).__name__ == "ClutterEnv" and len(ours) == len(drawn["clutter"]["parts"]) >= 5
        assert drawn["clutter"]["placed"] >= 3
        for goal in ("small_bolt", "nut"):  # nothing sits on a goal part
            g = env.part_pose(goal)[0]
            assert all(np.linalg.norm(p[:2] - g[:2]) > 0.02 for p in placed.values()), goal
        assert all(p[2] > -0.01 for p in placed.values())  # on the table, settled, not fallen through
        env.close()
    assert poses[0] == poses[1] and len(poses[0]) >= 3  # the same seed gives the same clutter
    vary.configure({})
    plain_env = vary.make_env(TASK, 7)
    assert type(plain_env) is T.TabletopEnv
    plain_env.close()


def test_engine_server_gets_a_new_env_per_episode_with_clutter() -> None:
    first = T.TabletopEnv(TASK)
    manager = E.EpisodeManager({TASK: first}, 90)
    vary.configure({})
    manager.reset({"task_id": TASK, "seed": 3})
    assert manager.envs[TASK] is first
    vary.configure({"clutter": 1})
    reply = manager.reset({"task_id": TASK, "seed": 3})
    assert manager.envs[TASK] is not first and type(manager.envs[TASK]).__name__ == "ClutterEnv"
    assert reply["step"] == 0 and set(reply["observation"]["images"]) == {"wrist", "left", "right"}
    manager.envs[TASK].close()
    vary.configure({})


# ---------------------------------------------------------------------------------------------------- start states
def test_mishap_start_leaves_the_arm_home_and_restarts_the_episode() -> None:
    plain_env = T.TabletopEnv(TASK)
    env = T.TabletopEnv(TASK)
    kinds, moved = [], 0
    for seed in range(20, 26):
        vary.configure({})
        plain_env.reset(seed)
        before = plain_env.part_pose("small_bolt")[0].copy()
        vary.configure({"start_recovery": 1.0, "start_home": 1})
        env.reset(seed)
        kind = vary.DRAWN["start"]
        kinds.append(kind)
        assert kind in ("dropped", "drop_attempt", "knocked", "failed")
        assert env.step_count == 0 and env.protective_stop is None and env.hold == 0
        assert np.allclose(env.target, T.HOME_Q, atol=2e-3)  # the policy finds the arm where judging starts it
        after = env.part_pose("small_bolt")[0]
        if kind in ("dropped", "knocked"):
            moved += int(np.linalg.norm(after - before) > 0.005)
            assert np.allclose(vary.DRAWN["parts"]["small_bolt"], after[:2], atol=1e-3)
        if kind == "failed":  # the plain scene again
            assert np.allclose(after, before, atol=1e-4)
        env.reset(seed)
        assert vary.DRAWN["start"] == kind and np.allclose(env.part_pose("small_bolt")[0], after, atol=1e-6)  # per seed
    assert moved >= 2 and len(set(kinds) - {"failed"}) >= 1, kinds
    vary.configure({})
    for e in (env, plain_env):
        e.close()


def test_arm_start_moves_the_arm_only() -> None:
    env = T.TabletopEnv(TASK)
    vary.configure({})
    env.reset(31)
    bolt = env.part_pose("small_bolt")[0].copy()
    vary.configure({"start_arm": 1.0})
    env.reset(31)
    assert vary.DRAWN["start"] == "arm_jitter" and env.step_count == 0
    assert np.abs(env.target - np.asarray(T.HOME_Q)).max() > 0.02
    assert np.allclose(env.part_pose("small_bolt")[0], bolt, atol=2e-3)
    vary.configure({"start_arm": 0.0})
    env.reset(31)
    assert vary.DRAWN["start"] == "home" and np.allclose(env.target, T.HOME_Q, atol=1e-9)
    env.close()


def test_after_everything_the_plain_episode_is_unchanged(env: T.TabletopEnv, plain: list) -> None:
    vary.configure({})
    assert rollout(env, 123) == plain


# ---------------------------------------------------------------------------------------------------- wire
def _obs(step: int) -> dict:
    img = np.full((36, 64, 3), 100 + step, dtype=np.uint8)
    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(img).save(buf, "JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"images": {c: b64 for c in vary.CAMS}, "proprio": {"joint_pos": [0.1 * step] * 6, "gripper": 0.5}}


def _mean(b64: str) -> float:
    from PIL import Image

    return float(np.asarray(Image.open(io.BytesIO(base64.b64decode(b64)))).mean())


def test_wire_rejects_engine_axes() -> None:
    with pytest.raises(ValueError):
        vary.Wire({"mass": 0.2}, 1)


@pytest.mark.parametrize("chunk", [False, True])
def test_wire_target_jitter_does_not_accumulate(chunk: bool) -> None:
    sd = 0.001
    wire = vary.Wire({"track_rad": sd}, 3)
    error = np.zeros(6)
    errors = []
    for _ in range(500 // (8 if chunk else 1)):
        action = ({"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.01] * 6, "gripper": 1.0} for _ in range(8)]}
                  if chunk else {"type": "joint_delta", "values": [0.01] * 6, "gripper": 1.0})
        wire.action(action)
        for a in (action["actions"] if chunk else [action]):
            assert np.abs(a["values"]).max() <= vary.MAX_DELTA and a["gripper"] == 1.0
            error += np.asarray(a["values"]) - 0.01
            errors.append(error.copy())
    errors = np.array(errors)
    assert 0.7 * sd < errors.std() < 1.3 * sd  # the target is off by one draw, at every step
    assert np.abs(errors[-100:]).max() < 6 * sd  # a random walk would be at about sd x sqrt(500) = 22 sd
    wire.reset()
    assert not wire.prev.any()


def test_wire_reading_noise_and_determinism() -> None:
    def run(seed: int) -> list:
        wire = vary.Wire({"joint_rad": 0.0005, "gripper": 0.3}, seed)
        out = []
        for k in range(300):
            obs = _obs(0)
            pictures = obs["images"]
            wire.observation(obs)
            assert obs["images"] is pictures  # no picture axis: pictures untouched
            out.append(obs["proprio"]["joint_pos"] + [obs["proprio"]["gripper"]])
        return out

    a = np.array(run(1))
    assert np.array_equal(a, np.array(run(1))) and not np.array_equal(a, np.array(run(2)))
    assert 0.8 * 0.0005 < a[:, :6].std() < 1.2 * 0.0005 and abs(a[:, :6].mean()) < 0.0001
    assert a[:, 6].min() >= 0.0 and a[:, 6].max() <= 1.0 and (a[:, 6] == 0.0).any() and (a[:, 6] == 1.0).any()  # clipped


def test_wire_real_gripper_reading() -> None:
    """A held part reads pad gap / 149.4 mm once the fingers are still; free or moving fingers read as they are."""
    def obs(g: float) -> dict:
        o = _obs(0)
        o["proprio"]["gripper"] = g
        return o

    def play(wire: vary.Wire, steps: list) -> list:
        out = []
        for cmd, g in steps:
            if cmd is not None:
                wire.action({"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0},
                                                                 {"type": "joint_delta", "values": [0.0] * 6, "gripper": cmd}]})
            o = obs(g)
            wire.observation(o)
            out.append(o["proprio"]["gripper"])
        return out

    # reset reading, open and free, closing (moving), stopped on a 30 mm shank (first reading: still the
    # simulator's), held, held, opening again, closed on nothing (pads meet at about 0.06)
    steps = [(None, 1.0), (0.55, 0.55), (0.0, 0.40), (0.0, 0.3212), (0.0, 0.3212), (0.0, 0.3210), (1.0, 0.9), (0.0, 0.06),
             (0.0, 0.06)]
    wire = vary.Wire({"real_grip": 0.1494}, 1)
    state = wire.rng.bit_generator.state
    seen = play(wire, steps)
    assert seen[:4] == [1.0, 0.55, 0.40, 0.3212] and seen[6:8] == [0.9, 0.06]
    assert abs(seen[4] - 0.030 / 0.1494) < 0.001 and abs(seen[5] - 0.030 / 0.1494) < 0.002  # 0.201: the real 0.203
    assert seen[8] == 0.0  # shut on nothing: the real gripper reads its command
    assert wire.rng.bit_generator.state == state  # no random draw
    assert abs(vary.gap_for_opening(0.4243) - 0.046) < 0.0002  # the M30 nut across flats
    wire.reset()
    assert play(wire, [(None, 0.3212), (None, 0.3212)]) == [0.3212, 0.3212]  # a new scene: no command yet
    assert play(vary.Wire({"gripper": 0.0}, 1), steps) == [g for _c, g in steps]  # axis off: readings untouched
    # the axis draws nothing and is left out of the per-axis streams, so every other axis keeps its own
    assert "real_grip" not in vary.DRAWING and vary.DRAWING == sorted(k for k in vary.AXES if not k.startswith("real_grip"))
    both, alone = vary.Wire({"real_grip": 0.1494, "gripper": 0.01, "joint_rad": 0.001}, 5), vary.Wire({"gripper": 0.01, "joint_rad": 0.001}, 5)
    a, b = obs(0.7), obs(0.7)
    both.observation(a), alone.observation(b)
    assert a["proprio"] == b["proprio"]
    # slow close: 8 steps shut from 0.55 report 0.55 - 6 x 0.042 (2 steps of dead time), then 0.084 per 2-step hold
    # down to the real 0.201; opening passes at once
    def chunk(cmd: float, n: int) -> dict:
        return {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": cmd}] * n}

    slow = vary.Wire({"real_grip": 0.1494, "real_grip_rate": 0.042}, 1)
    seen = []
    for cmd, n, g in [(None, 0, 1.0), (1.0, 4, 1.0), (0.55, 16, 0.55), (0.0, 8, 0.3212), (0.0, 2, 0.3212), (0.0, 2, 0.3212),
                      (0.0, 2, 0.3212), (1.0, 4, 0.8)]:
        if cmd is not None:
            slow.action(chunk(cmd, n))
        o = obs(g)
        slow.observation(o)
        seen.append(round(o["proprio"]["gripper"], 3))
    assert seen == [1.0, 1.0, 0.55, 0.298, 0.214, 0.201, 0.201, 0.8]
    with pytest.raises(ValueError):
        vary.Wire({"real_grip_rate": 0.042}, 1)
    assert not [k for k in vary.DRAWING if k.startswith("real_grip")] and len(vary.DRAWING) == len(vary.AXES) - 3
    # the simulator's reading under load: M30 shank 0.255 -> 30 mm -> 0.201, M30 nut 0.357 -> 46 mm -> 0.308, shut -> 0.009
    for g, real in [(0.255, 0.201), (0.357, 0.308), (0.445, 0.400), (0.073, 0.009)]:
        loaded = vary.Wire({"real_grip": 0.1494, "real_grip_held": 0.157}, 1)
        assert abs(play(loaded, [(None, 1.0), (0.0, g), (0.0, g)])[-1] - real) < 0.001


@pytest.mark.parametrize("delay", [1, 2])
def test_wire_delay(delay: int) -> None:
    wire = vary.Wire({"delay": delay}, 1)
    seen = []
    for k in range(6):
        obs = _obs(k)
        wire.observation(obs)
        seen.append(round(obs["proprio"]["joint_pos"][0] / 0.1))
    assert seen == [max(0, k - delay) for k in range(6)]
    wire.reset()
    obs = _obs(9)
    wire.observation(obs)
    assert round(obs["proprio"]["joint_pos"][0] / 0.1) == 9  # a new scene starts with an empty delay line


def test_wire_pictures() -> None:
    plain = _mean(_obs(0)["images"]["wrist"])
    noisy, bright = _obs(0), _obs(0)
    vary.Wire({"pixel": 10.0}, 1).observation(noisy)
    assert abs(_mean(noisy["images"]["wrist"]) - plain) < 1.0  # zero-mean
    from PIL import Image

    spread = np.asarray(Image.open(io.BytesIO(base64.b64decode(noisy["images"]["wrist"]))), dtype=float).std()
    assert 5.0 < spread < 12.0  # about the 10 grey levels asked for (JPEG smooths a little)
    wire = vary.Wire({"gain": 0.3}, 4)
    wire.observation(bright)
    for cam in vary.CAMS:  # each camera gets its own factor, the one the wire drew
        assert abs(_mean(bright["images"][cam]) / plain - wire.gains[cam]) < 0.02
    assert len({round(g, 6) for g in wire.gains.values()}) == 3
    small, large = _obs(0), _obs(0)
    vary.Wire({"jpeg": 20, "pixel": 10.0}, 1).observation(small)
    vary.Wire({"jpeg": 95, "pixel": 10.0}, 1).observation(large)
    assert len(small["images"]["wrist"]) < len(large["images"]["wrist"])


# ---------------------------------------------------------------------------------------------------- part positions
@pytest.mark.parametrize("path,target,grows", [
    (PUBLIC_JSON / "bolt_and_nut_to_fixture.json", 0.06, True),   # only the nut has room, and only along x
    (PUBLIC_JSON / "bolt_to_tray.json", 0.06, False),             # already at the engine's 6 cm limit
    (HARD / "hd_two_bolts.json", 0.06, True),
    (HARD / "hd_two_bolts.json", 0.03, True),
])
def test_spawn_spread_widens_within_engine_layout_rules(path: Path, target: float, grows: bool) -> None:
    entry = json.loads(path.read_text())
    grew = False
    for scene in entry.get("variants") or [entry]:
        full = {**{k: v for k, v in entry.items() if k != "variants"}, **scene}
        wide = vary.widen_spawns(full, target, lambda e: T.TableTask.from_json(e, default_visibility="public"))
        before = [p["spawn"].get("jitter", [0.01, 0.01]) for p in full["parts"]]
        after = [p["spawn"]["jitter"] for p in wide["parts"]]
        assert all(b <= a <= max(b, target) + 1e-12 for bs, as_ in zip(before, after) for b, a in zip(bs, as_))
        grew = grew or any(a > b for bs, as_ in zip(before, after) for b, a in zip(bs, as_))
        T.TableTask.from_json(wide, default_visibility="public")  # the engine accepts the widened layout
    assert grew == grows


def test_spawn_axis_reparses_the_public_tasks_last() -> None:
    """Irreversible in a process (the task parser stays wrapped), hence the last test of the file."""
    nut = {p.name: p for p in T.TASKS[TASK].parts}["nut"].spawn.jitter
    vary.configure({"spawn_m": 0.06})
    wide = {p.name: p for p in T.TASKS[TASK].parts}["nut"].spawn.jitter
    assert wide[0] > nut[0] and wide[1] == nut[1] and max(wide) <= 0.06
    hard = T.TableTask.from_json(json.loads((HARD / "hd_two_bolts.json").read_text()), default_visibility="public")
    assert max(max(p.spawn.jitter) for p in hard.parts) == pytest.approx(0.06)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_policy_flange_kinematics_match_the_engine(seed: int) -> None:
    """The learned-policy wrapper limits its flange speed with its own kinematics (no simulator in the judged
    container): distances between flange positions must match the engine's model."""
    import mujoco

    sys.path.insert(0, str(HERE.parent / "A_model" / "policy"))
    import ur_fk

    env = T.TabletopEnv(TASK)
    env.reset(1)
    m, d = env.model, mujoco.MjData(env.model)
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in E.ARM_JOINTS] if hasattr(E, "ARM_JOINTS") else list(range(6))
    rng = np.random.default_rng(seed)
    qs = rng.uniform(-3.0, 3.0, (6, 6))
    theirs = []
    for q in qs:
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        theirs.append(d.xpos[m.body("tool0").id].copy())
    ours = [ur_fk.flange(q) for q in qs]
    for i in range(1, len(qs)):
        assert abs(np.linalg.norm(ours[i] - ours[0]) - np.linalg.norm(theirs[i] - theirs[0])) < 1e-6
