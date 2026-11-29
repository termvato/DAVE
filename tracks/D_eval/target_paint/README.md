# Painting the part to move and its destination

At the beginning of an episode, the two fixed cameras see both the live scene and the requested goal scene. The washer experiment below keeps the live frame and the wording identical and changes which standing bolt carries the washer in the goal image. Cyan marks the washer to grasp. Amber marks its destination on the live frame.

![The same live scene with the smaller and larger supports painted for their respective goal images](washer-goal-paint.jpg)

## Camera results

Each of the three families has two requested goals on each of four scenes. Odd seeds exchange the spawn regions. Within a pair, JPEG-decoded live views matched by SHA-256. Seeds 22810–22813 were used for development. The second block, 43520–43523, was held out until the colour-mask comparison was fixed. The 24 held-out cases correspond to 12 distinct starting scenes.

| Both roles identified on the held-out scenes | Segmentation classes and text | Live/goal colour-mask comparison | Same comparison with live-camera noise |
| --- | ---: | ---: | ---: |
| Smaller or larger nut into its matching pocket | 2/8 | 8/8 | 8/8 |
| Bolt or nut into tray | 6/8 | 8/8 | 8/8 |
| Washer onto smaller or larger standing bolt | 6/8 | 8/8 | 8/8 |

The comparator ranks connected components of sub-23’s `segnet.safetensors` using the noun, size word and changes between the two images. The colour comparison uses the existing `part_mask` on JPEG camera frames. A component that disappears marks the source. For a seat, the component that appears marks the part in the goal image. For a washer, pixels added beside an existing bright component identify the support on the live image. The instruction selects the relation and the goal image supplies the instance. This experiment covers one requested move per episode, with matching simulated scenery and parked arms. It has no real-camera result.

`measure.py` scores the predictions against separately rendered simulator instance masks. A hit requires the intended instance to have the greatest overlap, with intersection over union of at least 0.10. The control with only photometric noise uses `tracks/beta/vary.py` on the live copy (2 grey levels of pixel noise, gain SD 0.05, JPEG quality 80). Without object motion, the raw support detector still found a bolt in three of the four held-out washer scenes. Requiring a disappearing source suppressed all false pairs on the twelve unchanged held-out scenes. Results by case are in [pixels.json](pixels.json).

## Controller integration

The binding projects each perceived bolt’s upright axis into the saved camera view. A camera votes when the closest projected candidate is within 35 pixels of the painted component centre and beats the next candidate by more than 18 pixels. A vote from one usable camera is sufficient. Conflicting votes and a missing departure or support return control to the existing selector. Explicit size or location descriptors retain the existing ONBASE word path. The controller and its internal simulator use the same selected support.

The closed-loop study compared the same physical layouts, goals and seeds, with force limits enforced on NVIDIA A10s. Against Meridian’s ONBASE, the first seed block rose from **5/8 to 8/8** when the wording admitted both standing bolts. On the four new seeds (59126–59129) the version requiring a visible departure rose from **6/8 to 8/8**. The first block recovered three placements on the larger bolt, while the independent block recovered two on the smaller bolt. The four explicit-word controls across those blocks had identical scores and step counts. This gain concerns two valid supports. A judged hidden task may have a single support.

On the published **sub-24** code at `90017a7`, two neutral-worded goals with the washer pictured on the smaller bolt went from **0/2 to 2/2**, completing in 152 and 164 steps. Moving the goal to the larger bolt on those same two layouts preserved both successes and their scores. The existing `g_w33_on_b30` and `hd_w33_on_b30` single-support controls also matched stock in steps, quality and score (four paired episodes). Overall this was 6/8 to 8/8 with zero protective stops under either controller. The stock test reused seeds from the held-out camera block and the first closed-loop trial. The independent ONBASE block used fresh seeds. All closed-loop results, including the first control selection when logged, are in [rollouts.json](rollouts.json).

`binding.diff` applies to Meridian’s private `probe-meridian-s23on` candidate. `binding.py` and `residual.py` become `rcpolicy/paint_binding.py` and `rcpolicy/paint_residual.py`. `stock24.diff` independently applies to the published sub-24 code at `90017a71bdab35932c9a3f888409bbfeca3682fe`. It carries both modules and instruments both washer paths. `RCP_PAINT_SUPPORT=1` enables the experimental behavior. The default is off. Use the patch appropriate to the integrator’s baseline.

To reproduce the paired measurements on the team’s evaluator volume, run the following from this checkout with the Modal CLI. The control and candidate share a GPU within each task. The action runs enforce force and other simulator safety limits.

```bash
modal run --profile danielbryars tracks/D_eval/target_paint/study.py::study --stage pixels --out /tmp/paint-pixels.json
modal run --profile danielbryars tracks/D_eval/target_paint/study.py::study --stage actions --first-seed 59126 --out /tmp/paint-actions.json
```

The camera stage uses the `probe-meridian-s23` package on `rc-track-d`. The action stage checks the ONBASE source hash before applying the experimental diff. [Private discussion](https://github.com/termvato/DAVE/issues/44#issuecomment-7248844837)

## Real-camera mode replay

When the episode starts in detected real-camera mode, the selector clears its pixel cache and retains no step-zero images. On the first draft, both real-mode cases read four named side images and projected two bolt candidates. After the change, target painting made zero image reads and zero projections in both real-mode cases. The stock fallback picked the larger bolt for either goal. In simulation, switching the goal image switched the chosen bolt for both the normal and fallback washer paths. The same agent instance was reused across camera-mode changes.

This was an isolated replay of `Agent.act` on a rendered scene. Both object poses were supplied to the selector, and the replay stopped at the first bolt refinement before issuing a motion. Real mode was activated through the existing step-zero gripper reading of 0.80. Physical camera detection remains untested. [Before and after rows](camera-mode.json)

After the camera-mode change, the eight paired sub-24 simulator cases reproduced every previous success, step count, quality and score across both builds. Stock finished six and the revised patch finished eight. The two smaller-bolt recoveries took 152 and 164 steps. [Episode rows](camera-guard-rollouts.json)

The regression runs inside the evaluator’s GPU container with the patched sub-24 checkout at `/sub`, its assets mounted under `/weights`, and the research folder mounted at `/study`.

```bash
MUJOCO_GL=egl PYTHONPATH=/sub:/pk/engine python /study/camera_mode_replay.py /study/cases.json
```
