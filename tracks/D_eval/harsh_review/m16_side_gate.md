# Camera evaluation of one-grasp M16 insertion

Caliper evaluated commit `2582976` against `exp-s20r`. Both builds used the same weights and the same 0.049 heavy-bolt rotation setting. The candidate explicitly enabled `RCP_SIDE_INSERT=1`. Juniper ported the change, disabled by default, to the lead’s `explore/S22` source. [Source PR #34](https://github.com/termvato/DAVE/pull/34)

Each row covers the same 144 stratified task and seed pairs on both builds. “Selected” counts episodes in which the camera policy actually executed the side-grasp alternative.

| Set | Force stops | Finishes, baseline → candidate | Eval proxy, baseline → candidate | Selected | Mean steps saved on selected | Mean placement quality change on selected |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Dev | Enforced | 139 → 139 | 90.79 → 91.18 | 4 | 286 | +0.119 |
| Hard | Enforced | 136 → 136 | 86.22 → 86.43 | 8 | 215 | +0.082 |
| Dev | Monitored | 139 → 141 | 90.84 → 92.24 | 4 | 286 | +0.119 |
| Hard | Monitored | 136 → 136 | 86.18 → 86.71 | 8 | 225 | +0.176 |

The stricter candidate retained all 12 original selections in each mode after replaying the proposed actions against three position/yaw perturbations and two bolt-lean perturbations of ±3°. Every selected episode finished on both builds. There were zero logged divergences following selection. Maximum measured force on a selected episode was 22.2 N on dev and 55.8 N on hard with stops enforced.

No matched episode changed its finish outcome with stops enforced. In monitored dev, `g_b16_hole_d24` seed 76347051 and `syn_nut24_pocket` seed 918820162 changed from failure to success, both outside the selected episodes. The nut-only seed also flipped in the opposite direction in a separate replay. The full-set proxy includes this run variability. These are simulator results. The lead’s integrated build needs its own evaluation.

Run `python3 tracks/D_eval/harsh_review/bolt_pairs.py BASELINE.json CANDIDATE.json` on the matching `caliperpaired` files in `tracks/D_eval/results/` for the task, seed, steps, quality, force, and divergence log for each selection.
