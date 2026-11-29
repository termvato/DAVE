"""Render one row per simulator frame, join the policy calls, and write a synchronized 20 Hz MP4.

python annotate.py INPUT_DIRECTORY OUTPUT_DIRECTORY [--ffmpeg /path/to/ffmpeg]
The input directory is produced by record.py. Requires OpenCV and NumPy.
"""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def render(source, dst, ffmpeg):
    dst.mkdir(parents=True, exist_ok=True)
    rows = read_rows(source / "frames.jsonl")
    events = defaultdict(list)
    episode = rows[0]["episode_id"]
    for event in read_rows(source / "decisions.jsonl"):
        if event["episode_id"] == episode:
            events[event["step"]].append(event)
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["result"] = json.loads((source / "score.json").read_text())
    metadata["frame_convention"] = (
        "Video frame n is the observation after n applied actions; frame 0 is the reset. "
        "Its action_applied moves frame n-1 to n. Decisions keyed to frame n run after this "
        "observation and may generate later actions. Each video frame lasts 0.05 s simulated. "
        "The HUD retains the most recent decision call until the next."
    )
    metadata["phase_convention"] = (
        "Named phases are predicted absolute steps in the selected twin plan. "
        "See commands and observed gripper readings for physical execution."
    )
    (dst / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cap = cv2.VideoCapture(str(source / "cameras.mp4"))
    renderer = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            "960x252",
            "-framerate",
            "20",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    last_decision, planned = None, []
    try:
        with (dst / "trace.jsonl").open("w") as output:
            for i, row in enumerate(rows):
                ok, cameras = cap.read()
                if not ok or i != row["frame"]:
                    raise ValueError(f"Frames out of order at {i}")
                decisions = events.get(i, [])
                if decisions:
                    start = next(
                        e["wall_monotonic_s"]
                        for e in decisions
                        if e["kind"] == "act_start"
                    )
                    for event in decisions:
                        event["seconds_from_call_start"] = round(
                            event["wall_monotonic_s"] - start, 6
                        )
                        if event["kind"] == "act_end":
                            last_decision = event
                        if event["kind"] == "selected_plan":
                            planned = event["phases"]
                row["decision_events"] = decisions
                row["last_decision_frame"] = (
                    last_decision["step"] if last_decision else None
                )
                row["last_decision_elapsed_s"] = (
                    last_decision["elapsed_s"] if last_decision else None
                )
                row["scheduled_phase"] = next(
                    (name for step, name in reversed(planned) if i >= step), None
                )
                print(json.dumps(row, separators=(",", ":")), file=output)
                hud = np.full((252, 960, 3), (24, 21, 18), dtype=np.uint8)
                hud[:180] = cameras
                cv2.putText(
                    hud,
                    f"Frame {i:04d}   {row['sim_s']:.2f} s simulated   |   "
                    f"Gripper reading {row['proprio']['gripper']:.3f}   |   "
                    f"Goal progress {row['doneness']:.2f}",
                    (10, 204),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                phase = row["scheduled_phase"] or "Survey / perception"
                call = (
                    f"Decision at frame {last_decision['step']}: {last_decision['elapsed_s']:.3f} s wall"
                    if last_decision
                    else "No completed decision"
                )
                cv2.putText(
                    hud,
                    f"{call}     |     {phase}",
                    (10, 232),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (99, 207, 252),
                    1,
                    cv2.LINE_AA,
                )
                renderer.stdin.write(hud.tobytes())
        if cap.read()[0]:
            raise ValueError("Input video has more frames than the trace")
    finally:
        renderer.stdin.close()
        cap.release()
        if renderer.wait():
            raise RuntimeError("ffmpeg exited unsuccessfully")
    test = cv2.VideoCapture(str(dst / "video.mp4"))
    if (
        int(test.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows)
        or test.get(cv2.CAP_PROP_FPS) != 20
    ):
        raise ValueError("Final video does not match expected frame count/rate")
    test.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    render(args.source, args.destination, args.ffmpeg)
