"""Exercise the normal agent entry through the first bolt refinement, before issuing any movement."""

import base64
import json
import os
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from rc_engine import cell
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from rcpolicy import geometry as G
from rcpolicy import paint_binding as binding
from rcpolicy.agent import Agent
from rcpolicy.robot import Robot


class StopAtBolt(BaseException):
    """Escape the policy generator when it requests its first bolt refinement."""


def jpeg(pixels):
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def load_scene(spec):
    env = TabletopEnv(TableTask.from_json(spec))
    try:
        obs = env.reset(43520, options={"profile": "public"})
        current = {c: jpeg(v) for c, v in obs.images.items()}
        goal = {c: jpeg(v) for c, v in env.episode_goal.frames().items()}
        parts = {}
        for entry in spec["parts"]:
            name = entry["id"]
            xyz, rot = env.part_pose(name)
            xyz[2] -= cell.BASE_Z
            parts[name] = G.PartState(name, entry["part"], xyz, rot, 1.0, {})
        scene = G.World(G.NOMINAL, parts, [("washer", "on")])
        return current, goal, scene, obs.joint_pos.tolist()
    finally:
        env.close()


def run(specs):
    scenes = [load_scene(spec) for spec in specs]
    assert scenes[0][0] == scenes[1][0]
    agent = Agent(Robot("/weights/assets"), None, log=lambda s: None)
    agent.twin = object()
    result = []
    # Each tuple selects a goal image, a step-zero gripper reading, and the fast-path setting.
    episodes = [
        (0, 1.0, True),
        (0, 0.8, True),
        (1, 0.8, True),
        (1, 1.0, True),
        (0, 1.0, False),
        (1, 1.0, False),
    ]
    for n, (goal_index, grip, fast) in enumerate(episodes):
        live, goal, world, joints = scenes[goal_index]
        obs = {
            "step": 0,
            "episode_id": f"replay-{n}",
            "task_id": "washer",
            "instruction": "Place the washer on the standing bolt.",
            "images": live,
            "goal": goal,
            "proprio": {"gripper": grip, "joint_pos": joints},
        }
        picked = []

        def refine(agent, part, *, picked=picked, **kwargs):
            if part.shape == "bolt":
                picked.append(part.name)
                raise StopAtBolt()
            yield from ()
            return part

        agent.perceiver = SimpleNamespace(
            initial=lambda agent, obs, world=world: world,
            refine=refine,
            last_mentions=[{"dest": "on", "on_mod": "standing"}],
            side=None,
        )
        if fast:
            agent.perceiver._refine = True
        with (
            patch.object(binding, "get_image", wraps=binding.get_image) as reads,
            patch.object(binding, "project", wraps=binding.project) as projections,
        ):
            try:
                agent.act(obs)
            except StopAtBolt:
                pass
            assert len(picked) == 1, "did not traverse washer support selection"
            result.append(
                {
                    "goal": specs[goal_index]["goals"][0]["on"],
                    "real": agent.robot.real_cam,
                    "path": "fast" if fast and not agent.robot.real_cam else "fallback",
                    "reads": reads.call_count,
                    "projections": projections.call_count,
                    "selection": picked[0],
                    "cached": agent._paint_home is not None,
                }
            )
    return result


if __name__ == "__main__":
    os.environ.update(RCP_PAINT_SUPPORT="1", RCP_WASHFIX="1", RCP_FIXER="0")
    packs = json.loads(Path(sys.argv[1]).read_text())[-1]
    rows = run(packs)
    for row in rows:
        if row["real"]:
            assert not row["cached"] and row["reads"] == row["projections"] == 0
            assert row["selection"] == "extra"
        else:
            assert row["cached"] and row["reads"] > 0 and row["projections"] > 0
            assert row["selection"] == row["goal"]
    print(json.dumps(rows, indent=2))
