"""Log bolt pose relative to the pad midpoint on each external engine step."""

import csv
import os
from pathlib import Path

from rc_engine.__main__ import main
from rc_engine.tasks.fixture import FIXTURE_BODY
from rc_engine.tasks.tabletop import TabletopEnv


def install(output):
    original = TabletopEnv.step

    def step(self, action):
        result = original(self, action)
        bolt = next((p for p in self.task.parts if p.part.part_id == "bolt_m16x50"), None)
        if bolt is None:
            return result
        if self.step_count == 1 or not hasattr(self, "_caliper_csv"):
            output.seek(0)
            output.truncate()
            self._caliper_csv = csv.writer(output)
            self._caliper_csv.writerow(
                [
                    "step",
                    "pad_x",
                    "pad_y",
                    "pad_z",
                    "bolt_z",
                    "rel_x",
                    "rel_y",
                    "rel_z",
                    "axis_x",
                    "axis_y",
                    "axis_z",
                    "left_pad_bolt",
                    "right_pad_bolt",
                    "pad_fixture",
                    "other_bolt_contacts",
                    "slide",
                    "torsion",
                ]
            )
        model, data = self.model, self.data
        left, right = (model.geom(f"gripper/{side}_pad1").id for side in ("left", "right"))
        flange = data.xmat[model.body("tool0").id].reshape(3, 3)
        center = (data.geom_xpos[left] + data.geom_xpos[right]) / 2
        part, rotation = self.part_pose(bolt.name)
        rel = flange.T @ (part - center)
        axis = flange.T @ rotation[:, 0]
        contacts = set()
        pad_fixture = False
        others = set()
        for contact in data.contact:
            a, b = map(int, contact.geom)
            for g, h in ((a, b), (b, a)):
                if self._geom_part.get(h) == bolt.name:
                    if g in (left, right):
                        contacts.add(g)
                    elif self._geom_part.get(g) != bolt.name:
                        others.add(model.body(model.geom_bodyid[g]).name)
                if g in (left, right) and model.body(model.geom_bodyid[h]).name == FIXTURE_BODY:
                    pad_fixture = True
        self._caliper_csv.writerow(
            [
                self.step_count,
                *center,
                part[2],
                *rel,
                *axis,
                int(left in contacts),
                int(right in contacts),
                int(pad_fixture),
                "|".join(sorted(others)),
                *model.geom_friction[left, :2],
            ]
        )
        return result

    TabletopEnv.step = step


if __name__ == "__main__":
    with Path(os.environ["CONTACT_TRACE"]).open("w", newline="", buffering=1) as output:
        install(output)
        main()
