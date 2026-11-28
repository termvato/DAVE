# E1 keypoint part detector: integration note for Track C (28 Nov)

What: `rcpolicy/kpnet.py`, a CenterNet-style head on Track C's ResNet-18 U-Net (initialised from segnet v1),
stride-2 output: per-kit-id centre heatmap (13 ids, incl. M12-M20 clutter nuts/washers), dense vectors to centre,
bolt head and tip, centre height, nut yaw (cos/sin 6a), pose (lying-flat / standing-edge / leaning). Plain torch +
torchvision (no ultralytics, no AGPL).

Weights: `e1/kpnet_v1.safetensors` (this branch, 57 MB) and Modal volume `rc-e1` (`kpnet_v1.safetensors`).
Trained 18 min on the laptop 4070, 7151 wrist views (home, 2 jittered surveys, 2 hovers per reset; 72 tasks incl.
B tasks_gen, rooms as the engine draws them), labels from engine poses (`dev/gen_kp.py`, `dev/train_kp.py`).

Call it:
    from rcpolicy.kpnet import KPDetector
    det = KPDetector("e1/kpnet_v1.safetensors")       # ~0.06 GB fp16 on GPU
    dets = det(rgb_640x360)  # list of dict(cls, score, probs, ctr, head, tip (px), z (m above table), yaw_img, pose)
In perception: set `RC_KP=/path/kpnet_v1.safetensors` -> `Perceiver.kp_relabel` gives every segmenter blob the
class of the strongest detection on it (survey + refine; non-target sizes -> clutter). `RC_KP_REFINE=0` limits it to
the survey. `RC_KP_XY=1` (untested in episodes) also takes the refine-view centre of lying bolts / flat nuts from it.

Measured [383 held-out views, seeds unseen in training, `dev/eval_kp.py`], segnet v1 + relabel vs kpnet v1:
- survey part type: 291/302 (96.4%) vs 302/302 (100%); clutter called a target 5/147 vs 0/147
- hover part type (raw class): 69.6% vs 89.7%
- hover xy, bolts: mean 4.9 mm (p90 10.7) vs 3.1 (p90 6.0); nuts 2.8 (p90 7.0) vs 1.4 (p90 2.4)
- worse with kpnet, keep segnet geometry: nut yaw 0.9 vs 9.8 deg; bolt head-direction flips 2.5% vs 6.3%;
  washer xy 2.8 vs 8.5 mm
Not measured: in-process episode score (Modal CPU bank started, stopped at 4 of 192 episodes on wrap-up; all 4
successes, too few to compare). Real-camera frames not tested. Next: `modal run dev/modal_kp.py::bank` (12 B tasks x
seeds, base vs RC_KP, CPU containers, ~5 min per episode), 12k more views already on volume `rc-e1/kp2`.
