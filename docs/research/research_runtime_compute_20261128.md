# Runtime compute research, 28 Nov 2026 (agent report, sources mostly unverified)
Ranked: (1) CEM/predictive sampling of grasp params in twin, worst-case/CVaR over ~13 perturbed twins (hydrax github.com/vincekurtz/hydrax checked; MuJoCo Warp, Real-is-Sim arXiv 2504.03597 unverified), 4-6 h, real-arm yes.
(2) Per-step success check (mask between fingers + gripper width) and retry next candidate (AHA 2410.00371, I-FailSense 2509.16072 unverified), 2-3 h.
(3) Wrist-camera visual servo for final nut alignment (KOVIS 2007.13960 etc., unverified), 3-5 h.
(4) Tray contact: slow last 2 cm + force margin (1-2 h); full contact sysid 5-8 h (2603.06218 unverified).
(5) Twin speed search: shrink segment durations while worst-case success holds, 2-4 h.
(6) SpatialHarness twin views (2610.12457, checked) less relevant.
Skip: residual RL, per-step MPPI in contact, VLM checkers.
Assigned: 1+2 -> C2; 5 -> Track C speed; 3 pending C2 oracle-vs-camera nut precision test.
