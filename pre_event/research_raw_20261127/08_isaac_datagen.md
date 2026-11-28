# 08: Mass demonstration generation in Isaac Sim / Isaac Lab, delivered as a LeRobot dataset

Question: if we can run the organisers' simulator during the event, what is the fastest way to produce thousands of
successful, varied pick/place/seat demonstrations (bolts, nuts, washers; UR12e + Robotiq 2F-140) and deliver them as a
LeRobot dataset with three cameras plus a goal image at 20 Hz? What do we do if we cannot run it?

Researched 27 Nov 2026. Local sources: Isaac Lab v2.3.2 at `~/IsaacLab` and LeRobot at `~/VatoLabs/lerobot`
(`git describe` = v0.6.1-188, i.e. the 0.6.2 development line). Both were read only. No GPU jobs were run, so every
throughput number below is either quoted from a source or marked [inference].

---

## 1. Bottom line

1. **The fastest route is a vectorised scripted expert, not Isaac Lab Mimic.** The expert is a state machine that
   reads privileged object and slot poses and drives differential IK, like `lift_cube_sm.py`. It runs hundreds of
   environments in lockstep on the GPU, needs no human demos and no subtask annotation, has a success check built
   in, and lets us tune speed and precision directly. Both feed the score formula: finishing gives 70, then precision
   × (5 + 10·log2(60/t)).
   - Mimic is designed for a handful of demos. It needs object poses at every recorded step and an IK (EEF-pose)
     action environment. Its throughput is documented as about 1000 demos in about 30 min state-only for an easy
     task, but about 4 h with 2 cameras and about 10 h for a harder visuomotor task.
   - Its generation success rate (DGR) falls sharply on precision insertion. MimicGen's own Factory Gear Assembly
     D1 figure is 8.2%.
   - Use Mimic only if the organisers' teleop dataset arrives as an Isaac Lab HDF5 with object poses.
2. **Keep rendering out of the inner loop wherever possible.** Camera rendering is where the time goes:
   - NVIDIA's own Mimic numbers are about 8× slower with cameras than without [read].
   - Option A (simple): run the scripted expert with `TiledCamera` for all three cameras, rendered once per 20 Hz
     step and batched across all environments.
   - Option B (more variety per trajectory): generate state-only, then re-render each successful trajectory 1–3
     times with different lights, materials and camera poses.
3. **Render on an RT-core GPU: L40S or RTX PRO 6000 on Modal, not H100.** Isaac Sim's requirements page says GPUs
   without RT cores (A100, H100) are not supported. H100 also has no NVENC hardware video encoder. Modal's own Isaac
   Lab example uses 4× L40S and the `nvcr.io/nvidia/isaac-lab:3.0.0-rc1` image.
4. **Isaac Lab ships no LeRobot converter.** The NVIDIA converters (IsaacLabEvalTasks, IsaacLab-Arena) write the
   GR00T-flavoured v2 layout. We should write our own small writer:
   - Use `LeRobotDataset.create(...)`, `add_frame` and `save_episode` from LeRobot 0.6.x (v3 format).
   - Run one shard per worker, then merge with `aggregate_datasets`.
5. **Skip Cosmos / GR00T-Dreams during the event.**
   - It takes about 10 min of GPU time per episode.
   - NVIDIA's own robustness claim for Cosmos-augmented Mimic data did not reproduce (Isaac Lab issue #9033,
     14 Nov 2026). NVIDIA's reply says the workflow is being deprecated in favour of **AutoData**.
   - In-sim domain randomisation of lights, materials and cameras is cheaper and matches what the organisers
     randomise.
6. **The biggest risks are not the pipeline:**
   - (a) whether the organisers' sim exposes object, slot and success state to us;
   - (b) whether the 2F-140 reliably grasps small parts, washers especially;
   - (c) whether our rendered frames match the evaluation renderer's look. Issue #9033 shows a `rendering_mode`
     mismatch alone takes released checkpoints from 2/4 to 0/4.
7. **Realistic timeline:** with one person on the expert and one on render/convert, the first 1–2k demos in LeRobot
   format arrive about 8–10 h after "sim in hand", and 5–10k about 12–14 h after. Most of the uncertainty is in the
   expert's grasp and seat success. Building a proxy of the full pipeline on our local Isaac Lab 2.3.2 **today**
   removes about 4–5 h from that.

---

## 2. What exists locally (Isaac Lab v2.3.2, read-only)

| Item | Path | Relevance |
|---|---|---|
| UR10e + 2F-140 gear assembly (RL insertion, joint-delta actions, 30 Hz: dt 1/120, decimation 4) | `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/deploy/gear_assembly/config/ur_10e/joint_pos_env_cfg.py` (`UR10e2F140GearAssemblyEnvCfg`) | Tuned 2F-140 actuator values and an 8-joint finger setter (`set_finger_joint_pos_robotiq_2f140`). Each episode **starts with the gear already grasped** (`set_robot_to_grasp_pose`), so the env only covers the insertion phase. Useful template plus an option to train an RL "seat" sub-expert [read] |
| UR10e + 2F-140 asset | `source/isaaclab_assets/isaaclab_assets/robots/universal_robots.py` (`UR10e_ROBOTIQ_GRIPPER_CFG`, `variants={"Gripper": "Robotiq_2f_140"}`; `gripper_drive` on `finger_joint` with stiffness 11.25, damping 0.1, effort 10; passive outer/pad joints) | Starting point if the organisers' UR12e asset misbehaves. Universal Robots publishes one combined "UR10e/UR12e" DH table [snippet] |
| Factory (Franka): PegInsert, GearMesh, **NutThread** (M16 nut/bolt USDs); Forge variants | `source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_tasks_cfg.py` (`NutM16`, `BoltM16`) | Ready nut/bolt assets for a proxy env. Contact-rich SDF physics is expensive [read] |
| AutoMate assembly/disassembly | `source/isaaclab_tasks/isaaclab_tasks/direct/automate/` (incl. `run_disassembly_w_id.py`) | Assembly-by-disassembly idea, see §8 [read] |
| Mimic scripts | `scripts/imitation_learning/isaaclab_mimic/{annotate_demos.py, generate_dataset.py, consolidated_demo.py}` | `generate_dataset.py` flags: `--task --num_envs --generation_num_trials --input_file --output_file --use_skillgen --enable_pinocchio --pause_subtask`, plus AppLauncher's `--headless --enable_cameras --device` [read] |
| Mimic core | `source/isaaclab_mimic/isaaclab_mimic/datagen/{data_generator.py, generation.py, waypoint.py, selection_strategy.py}` | `env_loop` waits for one action per env, then calls a single batched `env.step`. Per-env target computation runs in asyncio Python. Success is the env's `terminations.success`. Exports with `EXPORT_SUCCEEDED_ONLY` (or failures to a separate file if `generation_keep_failed`) [read] |
| Mimic env example | `source/isaaclab_mimic/isaaclab_mimic/envs/franka_stack_ik_rel_mimic_env.py` and `_cfg.py` | We must implement `get_robot_eef_pose`, `target_eef_pose_to_action`, `action_to_target_eef_pose`, `actions_to_gripper_actions`, `get_subtask_term_signals` (and `get_object_poses`). `SubTaskConfig(object_ref, subtask_term_signal, subtask_term_offset_range=(10,20), selection_strategy="nearest_neighbor_object", action_noise=0.03, num_interpolation_steps=5)` [read] |
| SkillGen / cuRobo wrapper | `source/isaaclab_mimic/isaaclab_mimic/motion_planners/curobo/{curobo_planner.py, curobo_planner_cfg.py}`; Mimic env `Isaac-Stack-Cube-Franka-IK-Rel-Skillgen-v0` | Creates one `CuroboPlanner` per env in `generate_dataset.py` [read] |
| Scripted state machines | `scripts/environments/state_machine/{lift_cube_sm.py, lift_teddy_bear.py, open_cabinet_sm.py}` | Warp-kernel state machine over `num_envs` (REST → APPROACH_ABOVE → APPROACH → GRASP → LIFT, `position_threshold=0.01`), driving `Isaac-Lift-Cube-Franka-IK-Abs-v0` [read] |
| Recording / replay / merge | `scripts/tools/{record_demos.py (--step_hz default 30), replay_demos.py (--validate_states, --validate_success_rate), merge_hdf5_datasets.py, hdf5_to_mp4.py, mp4_to_hdf5.py}`; `scripts/tools/cosmos/cosmos_prompt_gen.py` | Replay is **action** replay, so it is non-deterministic [read] |
| HDF5 recorder | `source/isaaclab/isaaclab/envs/mdp/recorders/recorders_cfg.py` (`ActionStateRecorderManagerCfg`: initial_state, post-step `states` = `scene.get_state(is_relative=True)`, pre-step `actions`, pre-step policy `obs`, post-step `processed_actions`) | Post-step states hold every articulation's joint positions. That lets us derive **joint-space action labels** (`a_t = q_{t+1}`) even when the generator ran in EEF-IK space [read] |
| State teleport | `source/isaaclab/isaaclab/scene/interactive_scene.py` (`get_state`, `reset_to(state, env_ids, is_relative)`) | Basis for kinematic re-rendering (§5) [read] |
| Cameras | `source/isaaclab/isaaclab/sensors/camera/{tiled_camera.py, tiled_camera_cfg.py}`; `scripts/benchmarks/benchmark_cameras.py`; `apps/rendering_modes/{performance,balanced,quality}.kit` (default `balanced`) | Run `benchmark_cameras.py` on day 1 to size the number of envs. The visuomotor stack env uses plain `CameraCfg` at 200×200 with DLAA [read] |
| Stack env timing | `manipulation/stack/stack_env_cfg.py`: `sim.dt = 0.01`, `decimation = 5` | That is **exactly 20 Hz**, so it can serve as the template for a 20 Hz proxy [read] |
| LeRobot converter in Isaac Lab | none (`grep -ril lerobot` over the source finds nothing) | We need our own writer [read] |

LeRobot side (local, read):
- `src/lerobot/datasets/lerobot_dataset.py`: `LeRobotDataset.create(repo_id, fps, features, root, robot_type,
  use_videos=True, image_writer_processes, image_writer_threads, batch_encoding_size, rgb_encoder, streaming_encoding,
  encoder_threads, ...)`, `add_frame(frame)` (needs a `'task'` key), `save_episode()`, `finalize()`.
- `src/lerobot/datasets/aggregate.py`: `aggregate_datasets(repo_ids, aggr_repo_id, roots, aggr_root, ...)` merges
  shards.
- `src/lerobot/configs/video.py`: the default `vcodec="libsvtav1"`. `vcodec="auto"` picks `h264_nvenc`/`hevc_nvenc`
  when present.
- `src/lerobot/envs/configs.py`: `IsaaclabArenaEnv` (`hub_path="nvidia/isaaclab-arena-envs"`, `state_keys`,
  `camera_keys`) together with `IsaaclabArenaProcessorStep`. LeRobot already evaluates Isaac Lab Arena envs through
  EnvHub, which is plausibly how the organisers wrap their sim with SmolVLA [inference].

---

## 3. Options compared

| Route | Human input | Setup effort for a new UR12e+2F-140 task | Throughput (source) | Precision / seat success | Verdict |
|---|---|---|---|---|---|
| **Scripted vectorised expert** (privileged poses + DiffIK state machine; template `lift_cube_sm.py`) | none | 3–5 h per task family (grasp offsets per part, approach/seat logic, retries) [inference] | Physics-bound and lockstep over hundreds of envs; state-only should reach thousands of demos per hour [inference] | Precise by construction (exact slot poses). Failures cluster in grasp physics | **Plan A** |
| **Isaac Lab Mimic** (MimicGen) | about 10 good source demos ("About 10 successful demonstrations are required") [read, teleop_imitation.rst] | Mimic env subclass + subtask signals + an IK-rel action env (2–4 h) [inference] | Franka stack: DGR ~50%, ~30 min state-only / **~4 h visuomotor** for 1000 demos; GR1 pick-place 65–80% DGR, 18–40 min / 1000 (RTX 6000 Ada); **GR1 nut-pour visuomotor 1000 demos ≈ 10 h** [read, local docs]. Arena: 100 demos with cameras take "30–60 minutes" [read, Arena docs] | Open-loop replay of transformed segments. MimicGen DGR: Three Piece Assembly D0 35.6%, Coffee D2 27.7%, **Factory Gear Assembly D1 8.2%** [read, arXiv 2310.17596]. Docs: "as high as 70% in simple cases, and as low as <1%" [read] | Plan B if the teleop data is Isaac Lab HDF5 with object states |
| **SkillGen** (Mimic + cuRobo transit motions) | same, plus **manual** start and end annotation | cuRobo install (pinned commit `ebb71702…`, CUDA 12.8 toolkit) + robot sphere config for UR + 2F-140 | **90–120 min / 1000 demos, 1 env, RTX 6000 Ada**; "performance gain is not very significant when num_envs is greater than 1"; ≥48 GB VRAM for ~5 envs [read, skillgen.rst] | DGR 40–70% on cube stack [read] | Too slow and fragile for 24 h |
| **cuRobo-only scripted** (plan collision-free approaches; scripted grasp/seat) | none | Install + UR config (cuRobo ships `ur10e.yml`/`.xrdf`, no 2F-140 config) [read, GitHub tree] | cuRobo v0.9.0 "cuRoboV2-Fast: 10x Faster" (5 Nov 2026), Apache-2.0 since v0.8.0 (Apr 2026) [read, GitHub releases]. Isaac Lab wrapper pinned to old API | Only needed if the fixture is cluttered | Optional add-on for approach paths |
| **AutoData** (NVIDIA's new home for MimicGen/DexMimicGen/SkillGen) | as Mimic | Needs Isaac Lab 3.0 @ `91a0906`, Arena 0.3.0, Isaac Sim 6.1, Python 3.12, "NVIDIA RTX GPU with RT cores and at least 16 GB VRAM" [read, support matrix] | No numbers published; v0.1.0. Generation defaults to state obs and `--enable_cameras` adds images [read, release notes] | same as Mimic | Use it only if the organisers ship Lab 3.0/Arena |
| **Cosmos Transfer / GR00T-Dreams** | n/a | Large model install | Transfer 2.5 (2B) in an industrial sim2real study: **median 10.8 min per episode** (arXiv 2610.28432) [snippet]; Transfer2 timing table ~12–15 min per clip on H100 [snippet] | n/a | **Skip** (see §6) |

---

## 4. Plan A in detail: vectorised scripted expert

**Prerequisite to settle in the first hour.** We need privileged state from the organisers' env:
- part poses, fixture and slot poses, part identities and the success predicate;
- a reset that applies their randomisation;
- the action interface (joint position targets plus gripper, 20 Hz).

If the env is an Isaac Lab `ManagerBasedRLEnv` (likely, given the H100/Modal/LeRobot stack), all of this sits in
`env.scene[...]`. If the env is a black box that only returns policy observations, Plan A and Mimic both break; see §9.

**Expert structure.** Copy the `lift_cube_sm.py` pattern: a warp or torch state machine over `num_envs`.
- States per part: `APPROACH_ABOVE(part) → DESCEND → CLOSE → LIFT → TRANSIT_ABOVE(slot) → DESCEND_ALIGN →
  RELEASE/SEAT → RETREAT`, then the next part for multi-part tasks.
- Grasp rules per part type:
  - **bolt:** top-down grasp on the shank or under the head, gripper axis ⟂ bolt axis.
  - **nut:** top-down grasp across the flats, with yaw snapped to the nearest 60° so it matches the **hex pocket**.
    The pocket yaw follows from the slot pose. This removes the hardest part of "seat" by construction.
  - **washer:** the 2F-140's 140 mm stroke and finger pads make thin washers the riskiest part. Try a rim pinch at a
    slight tilt, or a slide-to-edge pre-grasp. Budget the most iteration time here [inference].
- Seating: descend to slot pose + clearance at slow speed, open, retreat. Optionally add a small spiral or wiggle
  search if the success check fails (Factory/Forge use force-guided spiral search).
- **Speed is a direct score lever.** The score term is precision × (5 + 10·log2(60/t)): a 15 s demo is worth 25 per
  unit of precision against 15 for a 30 s demo. Tune velocity limits and thresholds so demos are fast but still
  succeed. Teleop demos are typically slow and full of pauses, and Mimic docs list "pauses in demonstrations" as a
  pitfall [read].
- **Variety.** Vary all of these per env:
  - grasp offset jitter (±3 mm, ±10° yaw within symmetry);
  - approach heights;
  - via-points;
  - speed scale (0.8–1.2×);
  - part order;
  - language templates;
  - plus the organisers' own reset randomisation (parts, materials, lights, room, fixture, cameras).
- **Recovery data (DART-style).** In 20–30% of episodes, inject a perturbation, for example an offset at grasp or
  pre-seat. The expert then re-plans from the true state. This puts correction behaviour into the dataset, which pure
  replay data lacks [inference; standard IL practice].
- **Labels.**
  - Record joint positions q_t and gripper state every 20 Hz step.
  - Action = commanded joint target (or q_{t+1}) plus gripper command, in whatever space the evaluation expects
    ("joint moves + gripper").
  - If the env's action is a joint-position target, log the DiffIK output directly. The IK action term computes
    `joint_pos_des` and then `set_joint_position_target` (`task_space_actions.py` ~L204–215) [read].
  - Alternatively, keep the env's joint action space and run DiffIK inside the expert.
- **Success filter.** Keep only episodes where their success predicate fires. Also store per-episode precision (pose
  error), so we can drop sloppy successes or weight them down.

**Throughput estimate** [inference, verify on day 1]:
- State-only: 256 envs × 300 steps (15 s at 20 Hz) per batch. At a pessimistic 500 env-steps/s for contact-rich
  small parts that is about 2.5 min per 256 episodes. 5k successful demos at 70% success take about 70 min on one GPU.
- Shard across GPUs: one Modal L40S container per shard with different seeds.

---

## 5. Cameras and rendering (the real bottleneck)

**Evidence on cost**
- With cameras, Mimic generation goes from ~30 min to **~4 h** per 1000 Franka-stack demos (2 cams, 200×200) [read,
  local docs].
- GR1 nut-pour visuomotor: **~10 h per 1000** on an RTX 6000 Ada [read].
- Arena: 100 demos with cameras take 30–60 min [read].
- The Isaac Lab paper (arXiv 2511.04831, Nov 2025):
  - the non-tiled USD camera runs out of memory above 48 parallel cameras;
  - the Tiled-Camera's throughput is the same for RGB and depth;
  - tiled cameras win at higher resolutions;
  - benchmarks ran on an RTX Pro 6000 [read, via fetch].
- No public tiled-camera FPS figure exists for L40S. Run `scripts/benchmarks/benchmark_cameras.py` (autotune mode
  finds the maximum number of cameras) on day 1.
- Older docs suggest about 256–512 cameras per scene on 4090-class GPUs, i.e. about 85–170 envs × 3 cams [snippet].

**Option A: render inline.** Use the scripted expert with three `TiledCameraCfg` (wrist, left, right) at the
evaluation resolution. Every 20 Hz step renders once for all envs. Failed episodes waste their renders (about 30%).
This is the simplest option and avoids replay non-determinism.

**Option B: state-only generation, then kinematic re-render.**
1. Record `scene.get_state()` per step.
2. Run a render pass with N envs, each assigned a different successful trajectory and a fresh visual randomisation
   (light, materials, camera poses).
3. For each frame: `scene.reset_to(state_t, is_relative=True)`, then `sim.render()`, then update the cameras. No
   physics stepping.

Benefits [inference]:
- every rendered frame is a success;
- the same trajectory can be rendered 2–3× under different visuals, a cheap diversity multiplier;
- physics and rendering scale separately.

Risk [inference]: verify that teleported poses reach the renderer (Fabric) without a physics step. Isaac Lab's own
replay steps physics, and `reset_to` plus `sim.forward()`/`render()` is not a documented render-only path. Test this
in the first 2 hours; if it fails, fall back to Option A.

Rough render budget [inference]: 5k demos × 300 frames × 3 cams = 4.5 M images.
- At 2k img/s that is about 40 min.
- At 500 img/s it is about 2.5 h.
- 4–8 L40S shards bring this to under 1 h, at about $2/h each on Modal (L40S $0.000542/s) [read, modal.com/pricing].

**GPU choice**
- Isaac Sim requirements: "GPUs without RT Cores (A100, H100) are not supported" [snippet of
  docs.isaacsim.omniverse.nvidia.com 5.0/6.2 requirements]. AutoData requires "RTX GPU with RT cores" [read].
- H100 has **no NVENC**; L40S has 3 NVENC and 3 NVDEC [snippet, NVIDIA Dynamo docs].
- So use **L40S (48 GB)** or **RTX PRO 6000 (96 GB, $0.000842/s)** on Modal for generation.
- The organisers score on H100s. If their renderer runs there, it is either a non-RTX path or an unsupported RTX path.
  Isaac Lab 3.0 adds kit-less **Newton Warp** and **OVRTX** renderers ("Newton Warp has the highest throughput", rgb +
  depth only) [snippet/read, Isaac Lab 3.0 renderer docs]. **Find out which renderer and `rendering_mode` the
  evaluation uses, and generate with exactly that.** Issue #9033 (14 Nov 2026):
  - `--rendering_mode performance` gives grainy `table_cam` frames (mean ≈115 against ≈103 in training) and the
    released checkpoints go **0/4**;
  - `balanced` gives 2–3/4;
  - Isaac Lab 3.0 changed the look again (mean ≈144) and switched `eef_quat` to XYZW;
  - the checkpoints score 0/12 there [read, GitHub issue].
- Check: compute per-camera mean/std histograms on our frames and on frames from an evaluation rollout, and keep them
  close.

**Cold start on Modal** [read, modal.com/docs/examples/isaac_lab]:
- Image: `modal.Image.from_registry("nvcr.io/nvidia/isaac-lab:3.0.0-rc1", add_python="3.11")`,
  `.entrypoint([])`, `ACCEPT_EULA=Y`, pip via Isaac's Python.
- Training on `gpu="L40S:4"` with 4096 envs per GPU; rendering on 1× L40S.
- The first Kit launch "spends minutes" compiling RTX shaders. The example copies a shader cache into per-process
  dirs. **Persist the shader cache on a Modal Volume** and warm it once.
- No image build time is given. The NGC image is large, so expect a long first pull [inference].
- Use `timeout=60*MINUTES` per shard as in the example, or longer.
- For our job, use the organisers' container if they publish one. Otherwise build from the NGC Isaac Lab tag that
  matches their version.

---

## 6. Cosmos / GR00T-Dreams / NVIDIA pipelines: what to take

- **Isaac Lab Cosmos workflow** (local `augmented_imitation.rst`):
  - Pipeline: `hdf5_to_mp4.py`, then Cosmos Transfer1 (7B, multi-control: depth, segmentation, edge), then
    `mp4_to_hdf5.py`, then `merge_hdf5_datasets.py`.
  - The doc's table shows Cosmos-Mimic 2k beating Mimic 2k under light intensity (62% vs 20%), light colour (78% vs
    30%) and background (69% vs 20%) [read].
  - **Contradicted / unreliable:** issue #9033 reports that "the published robustness gain of the Cosmos-Mimic 2k
    model does not reproduce on any released checkpoint". A comment shows the 2k model labels look swapped in the
    HF release. NVIDIA (peterd-NV) replied that "this workflow is in the process of being deprecated as Isaac Lab
    Mimic shifts towards AutoData" [read].
  - Cost: Transfer 2.5 runs about 10.8 min per episode (median) [snippet]. 1000 episodes would be about 180 GPU-hours.
  - **Not viable in 24 h.** The organisers already randomise lights, materials, room and camera poses in sim, so
    in-sim domain randomisation targets exactly those shifts.
- **GR00T-Dreams / DreamGen:** post-train Cosmos Predict on demos, generate "dream" videos, label actions with an
  IDM. NVIDIA says it produced GR00T N1.5's synthetic data "in 36 hours" [snippet, NVIDIA blog], on unknown hardware.
  This targets new behaviours or environments without a simulator. We have a simulator, so it is dominated. Skip.
- **IsaacLab-Arena** (active, pushed 27 Nov 2026):
  - Mimic generation via `--mimic --external_callback ...environment_registration_callback`.
  - A HDF5→LeRobot converter at `isaaclab_arena_policies/isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py`:
    GR00T v2-style layout, `imageio` libx264, `modality.json`, a DROID config that reads `curobo_v3_with_camera.hdf5`.
  - A cuRobo IK reachability validator (`isaaclab_arena_curobo/`).
  - A **Newton gear-insertion** workflow [read, GitHub tree].
  - Useful as reference code. Not drop-in for LeRobot v3 / SmolVLA.
- **IsaacLabEvalTasks `scripts/convert_hdf5_to_lerobot.py`:** the same GR00T-style v2 converter [read].
- **Our converter (recommended).** About 80 lines:
  - Features: `observation.images.{wrist,left,right}` (video), `observation.images.goal` (video of a constant frame;
    compresses to almost nothing), `observation.state` (6 joints + gripper), `action` (6 joint targets + gripper),
    `task` (language).
  - Settings: `fps=20`, `vcodec="h264_nvenc"` on L40S or `libsvtav1` on CPU.
  - Write one shard per worker, then `aggregate_datasets`.
  - Copy the key names and shapes from the organisers' teleop dataset so the two datasets mix without remapping.
- **Goal image.** For each successful episode, after success retract the arm to home, render the cameras again, and
  store that frame as the goal. Our working guess is that the organisers' goal image shows the finished
  configuration without the arm [inference]. Check against their provided goal images and match the camera they use.
  - Fallback: last frame of the episode (hindsight relabelling).
  - For multi-part tasks, also emit **sub-goal episodes** (prefix up to part k seated, goal = that state). This
    multiplies goal-conditioned samples for free.

---

## 7. Mimic route (Plan B) concretely, if we use it

Commands (Isaac Lab 2.3.2 docs, local `teleop_imitation.rst`):
```bash
./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/annotate_demos.py --device cpu --task <OurTask-Mimic-v0> --auto \
  --input_file ./datasets/dataset.hdf5 --output_file ./datasets/annotated_dataset.hdf5
./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/generate_dataset.py --device cpu --headless --num_envs 10 \
  --generation_num_trials 1000 --input_file ./datasets/annotated_dataset.hdf5 --output_file ./datasets/generated_dataset.hdf5
# add --enable_cameras for image obs (≈8x slower per the docs' own timings)
```

- Subtasks: `grasp_part` (object_ref = part) and `seat_part` (object_ref = fixture slot), per part. Use as few
  subtasks as possible, per the docs.
- Set the boundary after lift, not at contact, so the interpolation does not hit the table (docs' tip).
- Use `nearest_neighbor_object` selection, `action_noise ≈ 0.01–0.03` (lower for seat), and
  `num_interpolation_steps ≈ 5–10`.
- Implement `target_eef_pose_to_action` with an IK solve, so that the action stays in the evaluation's joint space.
- Known problems:
  - [community report] NutPour generation can end "0/10 successes" (issue #8080, Sep 2026; quarantined in CI).
  - Multi-env generation freezes silently for a UR10 surface-gripper task (#4473).
  - Rotations below 0.05 rad jump straight to the target in `interpolate_rotations`, which hurts fine seat alignment
    (#8272; closed as intended).
  - Physics replay is non-deterministic, so "collect more human demos than needed" (docs).
- **Prerequisite:** the source demos must carry **object poses per step** (Isaac Lab HDF5 `states`). If the
  organisers' teleop set is LeRobot video + joints only, we must first replay it in sim to recover states, and action
  replay is non-deterministic. That is often a blocker [inference].

---

## 8. 2F-140 / UR-specific pitfalls (community)

- Gripper or arm rotates and drifts when the fingers close, from contact-force asymmetry. Higher finger gains make it
  worse (#3347, #4083, UR3e/UR10e + 2F-140) [community report].
  - Mitigation: moderate finger gains (Isaac Lab's 2F-140 uses `gripper_drive` stiffness 11.25 and damping 0.1;
    inner finger stiffness 0.2), more solver iterations, higher friction on finger pads.
- Wrong USD variant leaves the 2F-140 joints unmovable. Fixed by using `Robotiq_2F_140_physics_edit.usd` (#3443)
  [community report].
- Newton physics: the 2F-85 deadlocks, the arm oscillates and links dislocate at 240 Hz (#5083). Body names are
  duplicated between PhysX and Newton (#8416, Oct 2026) [community report]. This matters if the organisers use the
  Newton backend.
- `body_state_w` for finger bodies looked wrong but was explained as correct PhysX behaviour (#4502). Use an explicit
  TCP frame (FrameTransformer) for grasp targets [community report].
- **Our mitigation:** in the first hour, measure the grasp success rate per part type with 256 envs before writing
  anything else. Washers are the likely worst case.

---

## 9. If the simulator is NOT runnable by us (only demos given): short list

1. **Hindsight goal relabelling:** goal = final frame, plus sub-goal prefixes for multi-part episodes (free; valid for
   successful demos).
2. **Image augmentation:** colour jitter, brightness/contrast, random resized crop ±5–10%, small rotations and
   perspective warps (approximates camera-pose randomisation), random erasing. Apply consistently across the three
   cameras per sample, and leave the goal image lightly augmented. This is the cheap stand-in for the organisers'
   lighting, material and camera randomisation.
3. **Temporal augmentation:** drop pauses and idle frames, and time-compress by 1.2–1.5× where joint targets stay
   trackable. This raises the speed term. It is risky for contact phases, so only compress free-space segments
   [inference].
4. **Mirroring:** swap left and right cameras with horizontal flips and mirror the joints (negate base yaw and
   wrist rotation). Only valid if the cell is left-right symmetric. Low priority.
5. **Action-noise or DART cannot be done without a simulator.** Rely on chunked actions and temporal ensembling in the
   policy instead.

---

## 10. Realistic timeline (sim in hand = T0)

| Step | Owner | Duration | Cumulative | Risk |
|---|---|---|---|---|
| Container up on Modal L40S plus locally; run one env headless with 3 cams; dump frames; identify renderer, `rendering_mode`, resolution, action space, success predicate, privileged state API | A+B | 1–1.5 h | 1.5 h | **High:** env API access; shader cache cold start |
| Grasp probe per part type (256 envs, scripted top-down grasp + lift) | A | 1 h | 2.5 h | **High:** 2F-140 on washers and small nuts |
| Full state machine (pick, transit, seat, retreat, retries, speed tuning) for public tasks; ≥60–70% success | A (+C) | 2–3 h | 5 h | **Highest:** seat precision, hex yaw, multi-part sequencing |
| In parallel: render path (inline TiledCamera, or Option B teleport re-render), goal-image capture, LeRobot writer and aggregate; frame-statistics check against an evaluation rollout | B | 3–4 h (in parallel) | 5 h | Medium: teleport-render correctness; look mismatch |
| Pilot: 200 demos end-to-end into LeRobot, then load with `LeRobotDataset`, visualise, and short training sanity run | A+B | 1 h | 6 h | Low |
| Scale: 4–8 L40S shards, state + render, 5k demos | B | 1.5–3 h | 8–9 h | Medium: VRAM / envs per GPU; encode time |
| Aggregate and push to HF; start main training with teleop + synthetic mix | B/D | 0.5–1 h | 9–10 h | Low |
| Keep generating (hidden-task-like variations: new part/slot combinations, distractors, harder lighting) and add as shards | A | rolling | to ~T0+16 h | Low |

**Answer:** about **8–10 h** from sim in hand to the first ~2–5k demos in LeRobot format, if the env exposes
privileged state, and about **5–6 h** if we pre-build the proxy pipeline today. The single riskiest step is getting
the scripted expert to seat parts reliably with the 2F-140. The pipeline plumbing is low risk.

---

## Claims tested

| Claim | Verdict | Why |
|---|---|---|
| Isaac Lab Mimic can turn a handful of demos into thousands | **Confirmed with caveats** | Docs: about 10 source demos give 1000 generated; DGR ~50–80% on easy tasks, "<1%" on hard ones; MimicGen Factory Gear D1 8.2% [read]. Precision seating is the hard case |
| Mimic generation is fast | **Unclear: fast state-only, slow with cameras** | ~30 min state against ~4 h visuomotor per 1000 (Franka); 10 h nut-pour visuomotor [read] |
| SkillGen/cuRobo improves generation | **Confirmed for quality, contradicted for speed** | 90–120 min/1000 with 1 env, little gain beyond 1 env, ≥48 GB for 5 envs [read] |
| Isaac Lab has scripted state-machine demos (lift_cube_sm) | **Confirmed** | `scripts/environments/state_machine/lift_cube_sm.py`, Warp kernel over num_envs [read] |
| Isaac Lab ships an HDF5→LeRobot converter | **Contradicted** (core) | None in v2.3.2. Converters exist in IsaacLabEvalTasks and IsaacLab-Arena, GR00T v2 style [read] |
| Isaac Lab has Factory/AutoMate/Gear envs usable for UR + 2F-140 | **Partially confirmed** | Only the Deploy GearAssembly env uses UR10e + 2F-140, and it starts pre-grasped. Factory/AutoMate are Franka [read] |
| Cosmos / GR00T-Dreams is a good lever for visual augmentation | **Contradicted for this event** | ~10 min/episode; NVIDIA's robustness table does not reproduce (#9033); workflow being deprecated [read/snippet] |
| H100 lacks RT cores, so rendering is problematic | **Confirmed** | Isaac Sim requirements: A100/H100 unsupported [snippet]; also no NVENC [snippet] |
| Modal runs Isaac Lab | **Confirmed** | Official example: NGC `isaac-lab:3.0.0-rc1`, L40S, shader cache compile "minutes" [read] |
| Tiled rendering makes 3-camera generation cheap | **Unclear** | Qualitatively yes (Isaac Lab paper); no L40S numbers published. Must benchmark [read/inference] |

---

## What this means for our plan (concrete settings)

**Today (pre-event):**
- Build a proxy on local Isaac Lab 2.3.2:
  - Take `stack_env_cfg` timing (dt 0.01, decimation 5 = 20 Hz).
  - Robot: `UR10e_ROBOTIQ_GRIPPER_CFG` with the gear-assembly 2F-140 actuator settings.
  - Parts: Factory `factory_nut_m16.usd` / `factory_bolt_m16.usd` and a simple fixture with a hex pocket.
- Write:
  - (1) the warp/torch state machine;
  - (2) three `TiledCameraCfg` cameras;
  - (3) the goal-image capture;
  - (4) the LeRobot v3 shard writer and `aggregate_datasets` merge;
  - (5) a Modal app with the shader cache on a Volume.
- Confirm with the organisers that pre-written data-generation code is allowed. The rules forbid pre-trained policies
  and private data, not code.

**On the day, ask the organisers:**
- the env API (privileged poses, success);
- the renderer and `rendering_mode`;
- camera resolution;
- the action convention (absolute joint targets vs deltas, gripper range);
- the teleop dataset format.

**Generation settings:**
- 20 Hz.
- Store images at the evaluation resolution, or the policy's input resolution if the evaluation downsamples.
- Use `h264_nvenc` on L40S, or `libsvtav1` with CPU workers.
- 128–256 envs per L40S state-only; set the number of rendering envs from the `benchmark_cameras.py` autotune.
- Visual randomisation per episode: lights (intensity, colour, position), materials (part, fixture, table), HDRI or
  room, ±2–5 cm / ±5° camera jitter.
- Mix: about 70% synthetic and 30% teleop per batch at first. Up-weight teleop if the evaluation look differs
  [inference].

**Quality gates:**
- Keep successes only.
- Store the pose error and drop the worst 10%.
- Per-camera pixel-mean/std check against evaluation frames.
- 20 random episodes visually reviewed before scaling.

---

## Surprises / high-upside ideas

1. **Fast and precise demos are a direct score multiplier.** A scripted expert can be tuned to finish in about 15 s
   with exact seating. Teleop data will be slower and noisier. Most teams will imitate the teleop speed.
2. **Re-render successful trajectories several times** under different lights, materials and camera poses (Option B).
   This multiplies visual diversity at render cost only, and goes straight at the organisers' randomisation.
3. **Recovery (DART-style) episodes:** inject perturbations and let the expert correct. Mimic and teleop data rarely
   include recoveries.
4. **Sub-goal relabelling** for multi-part tasks: free extra goal-image-conditioned episodes, likely helpful for hidden
   tasks that recombine parts and slots.
5. **Renderer and look mismatch is a silent killer** (#9033: 0/4 against 2/4 from `rendering_mode` alone). Matching
   the evaluation renderer is worth more than any augmentation.
6. **AutoData** is NVIDIA's new (v0.1.0, Isaac Lab 3.0, Arena 0.3, Sim 6.1) home for MimicGen, DexMimicGen and
   SkillGen. If the organisers' sim is Lab 3.0/Arena-based, it is the maintained path. Isaac Lab Mimic in 2.x is on a
   deprecation track.
7. **Assembly-by-disassembly** (AutoMate's idea; `direct/automate/run_disassembly_w_id.py`): pulling a part out of a
   pocket always succeeds, and reversing the trajectory gives an insertion path. It could serve as the seat sub-expert
   if scripted seating fails [inference; idea from AutoMate].
8. **RL seat sub-expert:** the Deploy GearAssembly env trains a UR10e + 2F-140 insertion policy at 4096 envs with
   joint-delta actions. A state-based RL seat expert trained during the event is allowed and could finish what the
   scripted expert cannot [inference].
9. **cuRobo went Apache-2.0** (v0.8.0, Apr 2026) and v0.9.0 is "10x faster" (5 Nov 2026). Isaac Lab's wrapper is
   pinned to an old commit, so mixing versions risks API breaks.

## Key sources
- Local: `~/IsaacLab/docs/source/overview/imitation-learning/{teleop_imitation,skillgen,augmented_imitation}.rst`;
  files cited in §2 (read 27 Nov 2026).
- Isaac Lab issue #9033 (14 Nov 2026), #8080 (27 Sep 2026), #8272 (2 Oct 2026), #4473, #4042, #3347, #4083, #3443,
  #5083, #8416, #4502: https://github.com/isaac-sim/IsaacLab/issues/
- AutoData docs: https://isaac-sim.github.io/AutoData/main/ (support matrix, release notes)
- Modal Isaac Lab example: https://modal.com/docs/examples/isaac_lab ; pricing https://modal.com/pricing
- Isaac Lab 3.0 renderer guide: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/configure_rendering.html
- Isaac Sim requirements (RT cores): https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
  [snippet]
- Isaac Lab paper: https://arxiv.org/abs/2511.04831 (Nov 2025)
- MimicGen: https://arxiv.org/abs/2310.17596 (DGR values from the HTML version)
- IsaacLab-Arena: https://github.com/isaac-sim/IsaacLab-Arena ; IsaacLabEvalTasks:
  https://github.com/isaac-sim/IsaacLabEvalTasks
- cuRobo releases: https://github.com/NVlabs/curobo/releases
- Cosmos Transfer 2.5 timing: arXiv 2610.28432 [snippet]; GR00T-Dreams blog:
  https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models
  [snippet]
- H100 NVENC: NVIDIA Dynamo video-decode GPU requirements [snippet]
