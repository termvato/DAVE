"""uv run --no-project --with pytest --with numpy --with mujoco==4.0.1 --with pillow pytest tracks/D_eval/test_seeds.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PACK = HERE.parents[1] / "reality-check-contestant-pack" / "reality-check-practice" / "engine"
sys.path[:0] = [str(HERE), str(PACK)]

import seeds  # noqa: E402
from rc_engine.tasks.tabletop import _draw_pose  # noqa: E402

PUBLIC = PACK / "rc_engine" / "assets" / "tasks"
BOLT_NUT = json.loads((PUBLIC / "bolt_and_nut_to_fixture.json").read_text())
TRAY = json.loads((PUBLIC / "bolt_to_tray.json").read_text())


@pytest.mark.parametrize("weights,index", [({"lying": 7, "leaning": 3}, 0), ({"lying": 7, "on_edge": 3}, 2),
                                           ({"lying": 2, "leaning": 1, "standing": 1}, 1), ({"lying": 1}, 3)])
def test_pose_matches_engine(weights: dict, index: int) -> None:
    for seed in range(0, 2_000_000_000, 7_919_191):
        assert seeds.draw_pose(weights, seed, index) == _draw_pose(tuple(weights.items()), seed, index)


@pytest.mark.parametrize("task,task_id,reps,wanted", [
    (BOLT_NUT, "bolt_and_nut_to_fixture", 4, {(0, "lying", "lying"): 2, (0, "leaning", "lying"): 1,
                                              (0, "lying", "on_edge"): 1}),
    (BOLT_NUT, "bolt_and_nut_to_fixture", 8, {(0, "lying", "lying"): 4, (0, "leaning", "lying"): 2,
                                              (0, "lying", "on_edge"): 1, (0, "leaning", "on_edge"): 1}),
    (TRAY, "bolt_to_tray", 8, {(0, "lying"): 2, (0, "leaning"): 1, (0, "standing"): 1, (1, "lying"): 4}),
])
def test_stratified_matches_engine_weights(task: dict, task_id: str, reps: int, wanted: dict) -> None:
    picked = seeds.stratified("dave-dev-v1", task_id, task, reps)
    assert len(set(picked)) == reps
    assert Counter(seeds.signature(task, s) for s in picked) == wanted
    assert picked == seeds.stratified("dave-dev-v1", task_id, task, reps)  # same seeds on every call


def _ep(task: str, seed: int, score: float) -> dict:
    return {"task": task, "seed": seed, "profile": "public", "score": score, "success": score >= 70}


@pytest.mark.parametrize("row,change,flips,total", [
    ("bolt_to_tray", 4.0, 0, 0.5),          # a public task weighs 1/8
    ("H1", 4.0, 0, 0.75),                   # a hidden one 1.5/8
    ("H3", 2.0, 0, 0.375),                  # H3 has two tasks here, only one of them moves by 4
    ("H4", 0.0, -1, 0.0),                   # a lost finish is reported, not averaged into the change
])
def test_judged_change(row: str, change: float, flips: int, total: float) -> None:
    import report

    groups = {"H1": ["a"], "H2": ["b"], "H3": ["c", "d"], "H4": ["e"]}
    tasks = [*report.PUBLIC, "a", "b", "c", "d", "e"]
    base = [_ep(t, s, 90.0) for t in tasks for s in (1, 2)]
    moved = {"bolt_to_tray": "bolt_to_tray", "H1": "a", "H3": "c"}.get(row)
    cand = [_ep(t, s, 94.0 if t == moved else 90.0) for t in tasks for s in (1, 2)]
    if row == "H4":
        cand = [{**e, "score": 3.0, "success": False} if (e["task"], e["seed"]) == ("e", 1) else e for e in cand]
    out = report.judged_change(base, cand, groups)
    assert out["rows"][row]["change"] == pytest.approx(change)
    assert out["rows"][row]["flips"] == flips
    assert out["total"] == pytest.approx(total)


@pytest.mark.parametrize("scores,cal,want", [
    ([90.0, 90.0], {"sd": 1.0, "intercept": 0.0, "slope": 1.0}, 90.0),      # no spread: the weighted mean
    ([80.0, 100.0], {"sd": 1.0, "intercept": 0.0, "slope": 1.0}, 80.0),     # mean 90 minus one standard deviation (10)
    ([80.0, 100.0], {"sd": 0.5, "intercept": 0.0, "slope": 1.0}, 85.0),     # half the penalty
    ([80.0, 100.0], {"sd": 1.0, "intercept": -8.0, "slope": 1.2}, 88.0),    # then the straight-line calibration
])
def test_headline(scores: list[float], cal: dict, want: float) -> None:
    import report

    groups = {"H1": ["a"], "H2": ["b"], "H3": ["c", "d"], "H4": ["e"]}
    eps = [_ep(t, s, x) for t in [*report.PUBLIC, "a", "b", "c", "d", "e"] for s, x in enumerate(scores)]
    assert report.headline(eps, groups, cal) == pytest.approx(want)
