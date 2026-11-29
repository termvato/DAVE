"""Minimal Isaac Sim RTX render test (no Isaac Lab): one cube, one light, one camera, 224x224 RGB via Replicator.

Run with Isaac Sim's own python:  /isaac-sim/python.sh render_smoke.py OUT.png
Prints SMOKE_OK with the image mean, or crashes inside the renderer start-up.
"""
import os
import sys
import time

t0 = time.time()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 224, "height": 224})
print(f"SMOKE app up {time.time() - t0:.1f}s", flush=True)

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402

rep.create.light(light_type="distant", intensity=3000)
rep.create.light(light_type="dome", intensity=500)
rep.create.cube(position=(0, 0, 0), scale=0.5)
cam = rep.create.camera(position=(2, 2, 2), look_at=(0, 0, 0))
rp = rep.create.render_product(cam, (224, 224))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach(rp)
t1 = time.time()
for _ in range(10):
    rep.orchestrator.step()
img = np.asarray(ann.get_data())
print(f"SMOKE_OK shape {img.shape} mean {img[..., :3].mean():.1f} std {img[..., :3].std():.1f} "
      f"render {time.time() - t1:.1f}s total {time.time() - t0:.1f}s", flush=True)
if len(sys.argv) > 1:
    from PIL import Image

    Image.fromarray(img[..., :3].astype(np.uint8)).save(sys.argv[1])
sys.stdout.flush()
os._exit(0)
