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
