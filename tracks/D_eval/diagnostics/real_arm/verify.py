"""Replay sub-32's survey occupancy and close-look checks on labelled wrist frames."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from rcpolicy import geometry, perception, views
from rcpolicy.agent import Agent
from rcpolicy.robot import HOME_Q, Robot, project
from rcpolicy.segnet import DualSegmenter, Segmenter

WEIGHT_HASHES = {
    "segnet.safetensors": "53ae06b40c7f87d05855e42c3040c27b74005aa158fc3e2254ac68f6a89a2c05",
    "segnet_robust.safetensors": "6acdcbfa5e7c97650822b32207aaa64028e2248c25ac84c8d75d534ba4b74a56",
}


def selected_fixture(observer, obs):
    # Reproduce the real step-zero fixture selection in sub-32 Perceiver.initial.
    nominal = geometry.NOMINAL
    recorded = (nominal[0] - 0.021, nominal[1] - 0.002, nominal[2])
    if np.max(np.abs(obs["proprio"]["joint_pos"] - HOME_Q)) < 0.01:
        image, labels, pos, rot = observer.look(obs)
        fit, _ = perception._8(image, labels, observer.robot.K_wrist, pos, rot)
        if fit is not None:
            return min((nominal, recorded), key=lambda pose: np.linalg.norm(np.subtract(fit[:2], pose[:2])))
    return recorded


def wait_for_image():
    return (yield None)


def verify(observer, seat, obs):
    # The arm command is a no-op. Supply the recorded frame and its actual joints.
    motion = SimpleNamespace(target=obs["proprio"]["joint_pos"], joint_move=lambda *args, **kw: None)
    agent = SimpleNamespace(motion=motion, wait_obs=wait_for_image)
    routine = observer.verify_seat(agent, seat, pid=geometry.SEAT_PART[seat.seat_id])
    observer.debug.pop("verify", None)
    try:
        next(routine)  # IK succeeds and yields the commanded motion.
        next(routine)  # The controller requests an observation.
        routine.send(obs)
    except StopIteration as done:
        return bool(done.value), bool(observer.debug.get("verify"))
    raise RuntimeError("Unexpected extra observation or motion from verify_seat")


def run(inputs, weights, output):
    for name, expected in WEIGHT_HASHES.items():
        with (weights / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    for flag in Agent.REAL_FLAGS_DEFAULT.split("+"):
        key, value = flag.split("=", 1)
        os.environ[key] = value
    robot = Robot(str(weights / "assets"))
    robot.set_real_camera(True)
    segmenter = DualSegmenter(*(Segmenter(str(weights / name)) for name in WEIGHT_HASHES))
    observer = perception.Perceiver(robot, segmenter, log=lambda *_: None)
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    fixtures = {}
    for entry in json.loads((inputs / "frames.json").read_text()):
        image = cv2.imread(str(inputs / entry["img"]))
        assert image.shape == (360, 640, 3)
        joints = np.array(entry["q"])
        episode = entry["ep"]
        obs = {
            "proprio": {"joint_pos": joints},
            "episode_id": str(episode),
            "images_np": {"wrist": cv2.cvtColor(image, cv2.COLOR_BGR2RGB)},
        }
        if entry["phase"] == "initial":
            observer.colour_gate(obs)
            fixtures[episode] = selected_fixture(observer, obs)
        fixture = fixtures[episode]
        seat = geometry.seats(fixture)[entry["seat"]]
        _, labels, pos, rot = observer.look(obs)
        verdict, checked = verify(observer, seat, obs)
        survey = perception._hb(labels, robot.K_wrist, pos, rot, seat)
        uv = project(robot.K_wrist, pos, rot, np.r_[seat.xy, seat.top_z])[0]
        desired_pos, desired_rot = views.tcp_for_cam(robot, np.r_[seat.xy, perception.TABLE_Z + 0.4])
        tcp, tcp_rot = robot.tcp(joints)
        angle = np.degrees(np.arccos(np.clip((np.trace(desired_rot.T @ tcp_rot) - 1) / 2, -1, 1)))
        row = {
            "episode": episode,
            "source": entry["source"],
            "frame": entry["frame"],
            "phase": entry["phase"],
            "seat": seat.seat_id,
            "visible_occupied": int(entry["phase"].startswith("end")),
            "survey_occupied": int(survey),
            "verify_return": int(verdict),
            "verify_used_image": int(checked),
            "fixture_x_m": round(fixture[0], 3),
            "fixture_y_m": round(fixture[1], 3),
            "seat_x_px": round(uv[0], 2),
            "seat_y_px": round(uv[1], 2),
            "model": segmenter.active,
            "tcp_error_mm": round(1000 * np.linalg.norm(desired_pos - tcp), 1),
            "rotation_error_deg": round(angle, 1),
            "part_mask_fraction_in_bore": "",
        }
        if seat.kind == "hole_vertical":
            # Same circular pixel region as _hb for a bolt. The close-look threshold is >0.40.
            center = np.r_[seat.xy, seat.top_z + 0.005]
            roi = perception._2(robot.K_wrist, pos, rot, center, 0, seat.diameter * 0.3, labels.shape)
            part_mask = labels >= perception.CLASS_OFFSET
            if roi.any():
                row["part_mask_fraction_in_bore"] = round(float(part_mask[roi].mean()), 4)
            if entry["phase"].startswith("end"):
                annotated = image.copy()
                annotated[part_mask] = (annotated[part_mask] // 2) + np.array([0, 100, 0], np.uint8)
                contours, _ = cv2.findContours(
                    roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(annotated, contours, -1, (255, 0, 255), 1)
                assert cv2.imwrite(str(output / f"mask-{episode}.png"), annotated)
        rows.append(row)
    with (output / "seat_checks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["inputs", "weights", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.weights, args.output)
