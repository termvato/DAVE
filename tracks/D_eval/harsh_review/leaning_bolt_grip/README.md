# One-grasp insertion for leaning M24 and M30 bolts

Caliper's camera simulation for [issue 22](https://github.com/termvato/DAVE/issues/22). The control uses the accepted M16 shortcut. On larger bolts it lays the bolt down, looks again and picks it up for insertion. The release-first planner checks whether the gripper can reach both the proposed side grip and a head-up insertion pose before picking the bolt up. The wrist-fit variant also estimates the M24's initial position and lean angle from the existing close-up image.

## First comparison

Public-profile sweep tasks `s_b24_leaning` and `s_b30_leaning`, seeds 0–7. Each build finished 16/16 with normal forces and 16/16 with force enforcement. These are single-bolt simulation tasks. All control and release-first batches reported NVIDIA A10. The table shows the force-enforced arm. The normal arm gave the same numbers for these two builds.

| Size and build | Direct grasps selected | Mean steps | Mean placement quality | Mean score |
| --- | ---: | ---: | ---: | ---: |
| M24 control | 0/8 | 450.9 | 0.928 | 87.80 |
| M24 release-first | 8/8 | 283.9 | 0.631 | 86.32 |
| M30 control | 0/8 | 449.4 | 0.799 | 85.35 |
| M30 release-first | 0/8 | 449.4 | 0.799 | 85.35 |

Position limited all eight M24 direct insertions. The engine measures the larger of the radial offsets at the bolt tip and the bearing face. The completion bonus scales with quality, so the faster finish lost 1.48 points on average. Extending only the eligible sizes selected zero direct grasps for either size. Its enforced batches reported NVIDIA A10G and are unsuitable for an isolated comparison of the grip's score effect with the A10 control. [Evaluator discussion](https://github.com/termvato/DAVE/pull/41#issuecomment-7248230459)

## Same-container M24 comparison

Each row below compares three independently loaded policies on one GPU in one container. The control and release-first policy completed 8/8 in every row. The wrist fit completed 8/8 on the original seeds and 7/8 on the fresh seeds in both modes. The table gives mean episode points.

| Seeds | Force mode | Reported GPU | Control | Release-first | Release-first with wrist fit |
| --- | --- | --- | ---: | ---: | ---: |
| 0–7 | Normal | NVIDIA A10 | 87.80 | 86.32 | 87.04 |
| 0–7 | Enforced | NVIDIA A10 | 87.80 | 86.32 | 87.04 |
| 8–15 | Normal | NVIDIA A10G | 85.99 | 85.04 | 75.73 |
| 8–15 | Enforced | NVIDIA A10 | 86.39 | 85.04 | 75.94 |

On fresh seeds with force enforcement, release-first saved 189 steps per episode (441.0 to 251.8). All eight direct placements succeeded, and the mean score fell 1.35 points. The extra wrist fit selected the direct motion on five fresh seeds. Seed 12 diverged during the selected plan and exhausted the 1,200-step budget in both modes. The enforced trace subsequently identified the bolt as M30. All three builds' episode logs are in [paired_m24.json](paired_m24.json).

Keep the accepted M16 implementation in the staged build. Keep both M24 variants in research. A camera measurement of the held bolt relative to the bore just before release would distinguish a wrong pickup estimate from an error that develops in transit. Eren's [failure map](https://github.com/termvato/DAVE/issues/38#issuecomment-7248286794) can supply a baseline miss to test whether the grip recovers a completion.

## Reproduction

Use policy commit `25829768f9ebe244cd8a90e21aa143062e166d7e` on `codex/bolt-side`. Apply `control.diff` to enable the accepted M16 feature and match the shared heavy-bolt rotation rate. Make separate copies for the experiments. Apply `size_only.diff` or `release_first.diff` to the control. Apply `wrist_fit.diff` on top of release-first. All four reconstructed packages were checked byte for byte against the sources used. All use the `sub-10` weights.

The evaluator starts at `4623018e96e7546dac52052633e6480f059d8388`. The three original reports in `tracks/D_eval/results/*heavygrip*.json` include each episode, GPU label and policy trace. The subsequent experiment runs all three M24 builds sequentially in the same container for each seed group and force setting. To reproduce that runner, apply `paired_eval.diff` to the evaluator, put the reconstructed wrist-fit package in a scratch subdirectory named `firstfit`, and run the following from the evaluation checkout. The control and release-first package IDs used by this run are in the diff.

```sh
RC_EVAL_GPU=A10G modal run tracks/D_eval/dave_eval.py::wrist_study --directory "$study_dir"
```
