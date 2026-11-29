"""Record MuJoCo's solved M16 contacts during the second lift in fixture seed 1."""

import csv
import os
from pathlib import Path

import mujoco
import numpy as np

from rc_engine.__main__ import main
from rc_engine.tasks.tabletop import TabletopEnv


def install(output):
    drive = TabletopEnv._drive
    check_box = TabletopEnv._check_box
    writer = csv.writer(output)
    writer.writerow([
        "step", "substep", "time_s", "pad", "bolt_geom", "contact_index",
        "pad_x_mm", "pad_y_mm", "pad_z_mm", "pad_normal_x", "pad_normal_y",
        "pad_normal_z", "edge_clearance_mm", "normal_force_N",
        "bolt_x_mm", "bolt_y_mm", "bolt_z_mm",
    ])

    def capture_drive(self, data, *args):
        step = getattr(self, "step_count", -1) + 1
        if data is not self.data or not 465 <= step <= 515:
            return drive(self, data, *args)
        self._pad_trace_substep = 0
        try:
            return drive(self, data, *args)
        finally:
            self._pad_trace_substep = None

    def capture_box(self, data):
        substep = getattr(self, "_pad_trace_substep", None)
        if substep is None:
            return check_box(self, data)
        self._pad_trace_substep = substep + 1
        bolt = next(p for p in self.task.parts if p.part.part_id == "bolt_m16x50")
        model = self.model
        for side in ("left", "right"):
            pad = model.geom(f"gripper/{side}_pad1").id
            basis = data.geom_xmat[pad].reshape(3, 3)
            base = [self.step_count + 1, substep + 1, data.time, side]
            found = False
            for index, contact in enumerate(data.contact):
                a, b = map(int, contact.geom)
                if pad not in (a, b):
                    continue
                other = b if a == pad else a
                if self._geom_part.get(other) != bolt.name:
                    continue
                found = True
                point = basis.T @ (contact.pos - data.geom_xpos[pad]) * 1000
                normal = basis.T @ contact.frame[:3] * (1 if a == pad else -1)
                edge = min(model.geom_size[pad, :2] * 1000 - abs(point[:2]))
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, force)
                body = model.geom_bodyid[other]
                bolt_point = data.xmat[body].reshape(3, 3).T @ (contact.pos - data.xpos[body]) * 1000
                writer.writerow([*base, model.geom(other).name, index, *point, *normal, edge, force[0], *bolt_point])
            if not found:
                writer.writerow([*base, "", "", "", "", "", "", "", "", "", 0, "", "", ""])
        return check_box(self, data)

    TabletopEnv._drive = capture_drive
    TabletopEnv._check_box = capture_box


if __name__ == "__main__":
    # The runner reads the completed rows while the engine is still alive.
    with Path(os.environ["CONTACT_TRACE"]).open("w", newline="", buffering=1) as stream:
        install(stream)
        main()
