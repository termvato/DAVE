"""Extract the two labelled wrist frames per placement from the pinned dataset."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import pyarrow.parquet as pq


def extract(dataset, output, alternate_m24=False):
    labels_path = Path(__file__).with_name("labels.csv")
    with labels_path.open() as stream:
        labels = {int(row["episode"]): row for row in csv.DictReader(stream)}
    if alternate_m24:
        labels = {ep: row for ep, row in labels.items() if row["seat"] == "bore_m24"}
    provenance = json.loads((dataset / "conversion_provenance.json").read_text())
    episodes = pq.read_table(dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    joints = {}
    for shard in sorted((dataset / "data/chunk-000").glob("*.parquet")):
        columns = ["episode_index", "frame_index", "observation.state"]
        for row in pq.read_table(shard, columns=columns).to_pylist():
            if row["episode_index"] in labels:
                joints[row["episode_index"], row["frame_index"]] = row["observation.state"][:6]
    output.mkdir(exist_ok=True, parents=True)
    frames = []
    videos = {}
    prefix = "videos/observation.images.wrist/"
    with ExitStack() as stack:
        for meta, source in zip(episodes, provenance, strict=True):
            episode = source["episode_index"]
            assert meta["episode_index"] == episode
            if episode not in labels:
                continue
            assert source["source_kind"] == "json"
            chunk, shard = (meta[prefix + key] for key in ("chunk_index", "file_index"))
            path = dataset / f"{prefix}chunk-{chunk:03}/file-{shard:03}.mp4"
            if path not in videos:
                videos[path] = cv2.VideoCapture(str(path))
                stack.callback(videos[path].release)
            video = videos[path]
            assert video.isOpened() and abs(video.get(cv2.CAP_PROP_FPS) - 20) < 0.01, path
            start = round(20 * meta[prefix + "from_timestamp"])
            last = source["frames"] - 1
            phases = (
                [("initial", 0), ("empty_plus_20", 20), ("end_minus_20", last - 20)]
                if alternate_m24
                else [("initial", 0), ("end", last)]
            )
            for phase, frame in phases:
                assert video.set(cv2.CAP_PROP_POS_FRAMES, start + frame)
                ok, image = video.read()
                assert ok and round(video.get(cv2.CAP_PROP_POS_FRAMES)) == start + frame + 1
                name = f"ep{episode:03}_{phase}.png"
                assert cv2.imwrite(str(output / name), image)
                frames.append(
                    {
                        "ep": episode,
                        "phase": phase,
                        "frame": frame,
                        "img": name,
                        "q": joints[episode, frame],
                        "source": source["source_path"],
                        "seat": labels[episode]["seat"],
                    }
                )
    assert len(frames) == (3 if alternate_m24 else 2) * len(labels)
    (output / "frames.json").write_text(json.dumps(frames, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--alternate-m24", action="store_true", help="Test a second real view one second in from each end"
    )
    args = parser.parse_args()
    extract(args.dataset, args.output, args.alternate_m24)
