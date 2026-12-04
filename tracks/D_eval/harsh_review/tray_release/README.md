# Early release on ordinary tray goals

Caliper's simulation comparison for [issue 40](https://github.com/termvato/DAVE/issues/40). The prototype adds 12 or 25 mm to the existing tray drop height for a washer, a nut or a bolt carried sideways. It uses the existing path over the fixture and the existing descent, gripper and force checks. Hanging bolts and standing goals keep their original set-down.

## Expert with simulator poses

The force-enforced trials used the expert and planner from `explore/S22` at `51dfc0e`, including the camera policy's planner overrides and motion limits. Each variant played the same public-profile seeds. The first sweep used seeds 0–7 with 0, 12 and 25 mm added. The fresh comparison used seeds 8–23 with 0 and 12 mm. Those 248 episodes are in [expert_runs.csv](expert_runs.csv).

| Fresh seeds | Control finishes | +12 mm finishes | Control mean points | +12 mm mean points | Control peak force | +12 mm peak force |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Public bolt to tray | 15/16 | 16/16 | 99.14 | 105.49 | 198.0 N | 46.6 N |
| Three parts to tray | 14/16 | 14/16 | 79.25 | 78.96 | 108.4 N | 70.7 N |
| M36 nut to tray | 16/16 | 16/16 | 105.36 | 105.45 | 52.7 N | 38.5 N |
| Washer to tray | 15/16 | 15/16 | 99.67 | 99.82 | 138.2 N | 52.8 N |

On the public task, seed 12 accounted for the recovered finish. The other 15 shared finishes saved 1.1 steps on average. Three-part tray seed 8 lost a finish and seed 20 gained one. Across shared three-part finishes the higher release added 14.2 steps. On the first eight seeds the standing M16 control task matched exactly at each setting.

## Camera evaluation

On public tray seeds 0–15, changing the release height for all ordinary tray goals on S22 raised enforced finishes from 15/16 to 16/16 and mean score from 96.91 to 103.12. Public seed 12 stopped at 193.8 N in the control and finished at 39.4 N in the trial. Seed 1 finished both times at 120.6 and 50.5 N respectively. On three-part tray, both versions finished 12/16. The trial recovered seeds 0 and 3 and lost seeds 6 and 7.

On published sub-23, requiring just one perceived part missed seed 12. The camera saw a bolt and a nut and selected only the bolt for the tray. Requiring one ordinary tray goal allowed the intended correction even with a decoy. In the normal public arm this second guard kept 16/16 finishes and moved mean score from 102.82 to 103.12. Under force enforcement it recovered seed 12 and moved mean score from 96.91 to 103.12 (15/16 to 16/16). The final candidate's packaged self-test passed all 16 checks.

On the three-part task the one-goal guard moved force-enforced finishes from 10/16 to 11/16 at mean scores of 56.49 and 60.59. It recovered seed 7 and lost no paired finishes. The original 153.5 N stop on seed 15 persisted. The guard counts the planner's current candidate goals. It can run in a multi-part scene. On seed 7 both arms' three-goal candidate failed at 332 steps, then both two-goal candidates failed at 236 steps. Their single-nut fallback differed (122 steps and 46 N in the control, 121 steps and 27 N in the trial). The candidate finished at step 1,173 and the control timed out at 1,200. Raw traces for this seed are in [three_part_seed7.json](three_part_seed7.json).

I recommend Vato gate the one-goal guard on the staged simulator build. The public score gain comes mainly from a recovered completion. Shared public finishes saved only 1.1 steps on average under enforcement. This is a targeted test on the public variation profile. The staged build, wider variation and real-arm behavior have separate evaluation paths.

[camera_runs.csv](camera_runs.csv) records every paired camera episode's task, seed, GPU, variant, force mode and episode result.

## Reproduction

Apply [release_height.diff](release_height.diff) to the S22 packaged expert. It changes only `rcpolicy/bexpert/experts.py`. The two settings in the fresh comparison are `RC_TRAY_EXTRA_DROP_MM=0` and `RC_TRAY_EXTRA_DROP_MM=12`. Each true-pose episode used `Twin().ex.expert_generic`, `SK_ROTSTEP=0.049`, a 1,200-step budget and enforced safety stops. The camera comparison uses the S22 policy and `sub-10` weights in the Track D evaluator at `4623018`. Within each group of four seeds, both settings run consecutively on one GPU with independent engine, policy and scratch directories. It uses the ordinary public variation profile and enforced safety stops.

For the submitted sub-23 trial apply [the single-goal patch](../../../incoming/17-single-tray-release.diff) and set `RC_TRAY_SINGLE_HIGH=1`. The default is off. Both packaged sources passed the 16-check self-test.
