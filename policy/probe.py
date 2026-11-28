"""DAVE sub-01: a probe of the judged machine. Holds the arm still with the gripper open and logs what our
real policies need to know: hardware, memory limit, packages, GPU speed, JPEG decode, MuJoCo EGL rendering,
and the observation format. Log lines start with [probe] and stay compact (the log keeps the first 50 and
last 150 lines per policy start).
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

from rc_sdk.policy import Policy

HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def _p(*a: Any) -> None:
    print("[probe]", *a, flush=True)


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()[:200]
    except Exception as e:  # noqa: BLE001
        return f"n/a ({type(e).__name__})"


def _try(label: str, fn) -> None:
    t = time.perf_counter()
    try:
        out = fn()
        _p(f"{label}: {out} ({(time.perf_counter() - t) * 1000:.0f} ms)")
    except Exception as e:  # noqa: BLE001
        _p(f"{label}: FAILED {type(e).__name__}: {str(e)[:160]}")


class ProbePolicy(Policy):
    def load(self) -> None:
        w = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        if not (w / "model.safetensors").is_file():
            raise RuntimeError(f"{w}/model.safetensors missing")
        import platform
        import sys

        _p("python", sys.version.split()[0], platform.machine(), "cpus", os.cpu_count())
        _p("cgroup memory.max", _read("/sys/fs/cgroup/memory.max"), "| cpu.max", _read("/sys/fs/cgroup/cpu.max"))
        _p("meminfo", " ".join(_read("/proc/meminfo").split()[:6]))
        for d in ("/scratch", "/dev/shm", "/weights", "/submission"):
            try:
                st = os.statvfs(d)
                _p(f"fs {d}: free {st.f_bavail * st.f_frsize / 2**30:.1f} GiB, writable {os.access(d, os.W_OK)}")
            except Exception as e:  # noqa: BLE001
                _p(f"fs {d}: {type(e).__name__}")
        _p("env", {k: v for k, v in os.environ.items() if k.startswith(("RC_", "MUJOCO", "HF_", "CUDA", "NVIDIA", "OMP"))})
        from importlib import metadata

        vers = {}
        for pkg in ("torch", "lerobot", "transformers", "mujoco", "mink", "timm", "opencv-contrib-python-headless",
                    "onnxruntime-gpu", "jax", "numpy", "pillow", "scipy", "open3d", "ikpy", "rc-runtime", "rc-sdk",
                    "rc-engine"):
            try:
                vers[pkg] = metadata.version(pkg)
            except Exception:  # noqa: BLE001
                vers[pkg] = None
        _p("versions", vers)
        rc = sorted({d.metadata["Name"] for d in metadata.distributions() if d.metadata["Name"]
                     and d.metadata["Name"].lower().startswith(("rc", "whistle"))})
        _p("rc* dists", rc)
        import importlib.util

        _p("importable", {m: importlib.util.find_spec(m) is not None
                          for m in ("rc_engine", "rc_runtime", "rc_sdk", "mink", "cv2", "torchvision")})

        import torch

        _p("cuda", torch.cuda.is_available(), torch.version.cuda,
           torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
           f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB" if torch.cuda.is_available() else "")
        if torch.cuda.is_available():
            def mm():
                a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(20):
                    a @ a
                torch.cuda.synchronize()
                return f"{20 * 2 * 8192**3 / (time.perf_counter() - t) / 1e12:.0f} TFLOPS bf16"
            _try("matmul", mm)

            def r18():
                import torchvision
                m = torchvision.models.resnet18(weights=None).cuda().eval().half()
                x = torch.randn(6, 3, 360, 640, device="cuda", dtype=torch.half)
                with torch.no_grad():
                    for _ in range(3):
                        m(x)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(20):
                        m(x)
                    torch.cuda.synchronize()
                return f"resnet18 fp16 6x360x640: {(time.perf_counter() - t) / 20 * 1000:.1f} ms/batch"
            _try("resnet18", r18)

        def egl():
            import mujoco
            xml = ('<mujoco><worldbody><light pos="0 0 2"/><geom type="plane" size="1 1 .1"/>'
                   '<body pos="0 0 .2"><freejoint/><geom type="box" size=".05 .05 .05"/></body></worldbody>'
                   '<visual><global offwidth="640" offheight="360"/></visual></mujoco>')
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            r = mujoco.Renderer(m, 360, 640)
            mujoco.mj_forward(m, d)
            r.update_scene(d)
            r.render()
            t = time.perf_counter()
            for _ in range(20):
                r.update_scene(d)
                r.render()
            return f"MuJoCo {mujoco.__version__} render 640x360: {(time.perf_counter() - t) / 20 * 1000:.1f} ms"
        _try("mujoco_egl", egl)

        def find_models():
            hits = []
            for root in ("/usr", "/opt", "/app", "/srv", "/home"):
                for p in Path(root).rglob("*.xml") if Path(root).exists() else []:
                    s = str(p).lower()
                    if any(k in s for k in ("ur12", "2f140", "2f_140", "robotiq", "rc_engine", "embodiment")):
                        hits.append(str(p))
                        if len(hits) >= 8:
                            return hits
            return hits
        _try("robot model files in image", find_models)
        self.n = 0
        self.t_decode = 0.0
        self.t0 = time.perf_counter()
        _p("load done")

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        step = obs.get("step", -1)
        public = obs.get("task_id") in ("bolt_to_tray", "bolt_and_nut_to_fixture")
        if step == 0 and public:  # never log anything about hidden tasks (rules: do not try to learn them)
            from PIL import Image

            t = time.perf_counter()
            sizes = {}
            for grp in ("images", "goal"):
                for k, v in obs[grp].items():
                    raw = base64.b64decode(v)
                    sizes[f"{grp}.{k}"] = (len(raw) // 1024, Image.open(io.BytesIO(raw)).convert("RGB").size)
            self.t_decode = (time.perf_counter() - t) * 1000
            _p(f"step0 task={obs.get('task_id')} instr={obs.get('instruction')!r}")
            _p(f"step0 jpeg KiB/size {sizes}; decode 6 imgs {self.t_decode:.1f} ms")
            _p(f"step0 proprio {obs.get('proprio')}")
        self.n += 1
        if public and self.n % 25 == 0:
            _p(f"calls {self.n} step {step} wall {time.perf_counter() - self.t0:.1f} s")
        return {"type": "action_chunk", "actions": [HOLD] * 16}
