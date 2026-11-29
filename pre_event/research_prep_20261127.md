# Prep research and pilots, 27 Nov 2026 (evening before the event)

Three agent reports (web summaries + local LeRobot source) and local pilots. "(unverified)" = not read on a primary page.

## Pilots run here
- preflight.py end to end on SmolVLA + lerobot/svla_so101_pickplace, 60 steps, batch 4, RTX 4070 8 GB: PASS, loss
  0.898 -> 0.554. Needs --rename_map for camera names and --policy.empty_cameras=1; policy type read from checkpoint.
- Modal: CLI installed in .venv, token present (profile termvato), T4 smoke test ran (modal_hello.py).
- MuJoCo Menagerie (commit f3b6013) has UR5e, UR10e, Robotiq 2F-85; NO UR12e, NO 2F-140. UR10e loads; stock position
  actuators kp 5000, kv 500, force limits 330/330/150/56/56/56 N m; 0.2 rad step on the lift: 63 % in 0.106 s.

## Event facts: two sources disagree in places
- Vato's pasted event page (logged-in, newest): UR12e + 2F-140, any model, SmolVLA starter, 20 Hz, 1 submission/h on
  H100s on Modal, weights from one public HF repo at /weights offline, top 3 to the real arm.
- Public pages (aiengine.build FAQ, inventory, schedule), possibly older: tele-op dataset PROVIDED; synthetic data
  generated during the event "very much yes"; private datasets or a policy trained earlier: NO; "around 3B parameters
  is the sweet spot"; Isaac Sim is the only simulator named (as a resource, not confirmed as the scorer); Dell GB10
  units on site; prizes "judged on real hardware and the sim-to-real gap". No public starter repo or dataset found.
- Desmond Zee designs the challenge and infrastructure: the person to ask.

## Policy (agent 3, with file:line checks in ~/VatoLabs/lerobot)
- No LeRobot policy has a goal-image slot. Route: add the goal image as a 4th image key (observation.images.goal),
  repeated every frame; SmolVLA and pi0.5 iterate over all image features (smolvla/modeling_smolvla.py:391,
  pi05/modeling_pi05.py:1378). Must be fine-tuned with it.
- SmolVLA: 450M, instruction tokenizer capped at 48 tokens (configuration_smolvla.py:60), VLM frozen by default,
  docs: 20k steps ~4 h on one A100 at batch 64.
- pi0.5: ~3B, tokenizer 200 tokens, documented budget 30k steps batch 64 on an 80 GB GPU; needs the gated PaliGemma
  tokenizer bundled for offline load; needs q01/q99 stats or MEAN_STD mapping.
- FLUX 3 Action: 7B, LeRobot docs say the integration "still needs GPU and robot validation"; goal image not
  supported; grid camera layout untrained. Stretch only.
- Insertion with chunked imitation: errors inside a chunk are not corrected, so use short execution horizons near the
  seat (ResiP, arXiv 2407.16677). Wrist camera matters for locating the target.
- Pretrained VLAs hold up under visual shift far better than ACT (pi0 -13.8 points vs ACT -42.8 on unseen objects and
  positions, arXiv 2511.11298, authors' own).

## Synthetic data (agent 4)
- Rank 1 if the event's sim is runnable: replay the given demos with perturbed object poses, keep successes
  (MimicGen-style; reported generation success 66-82 % on threading/assembly tasks in sim, authors' own).
- Rank 2, robot-agnostic, buildable tonight: image augmentation consistent across the 3 views and the goal image
  (colour, lighting, crop/shift); generative re-texturing per frame breaks temporal and multi-view consistency.
- Rank 3: own MuJoCo scripted generator (IK waypoints). Data from a DIFFERENT simulator is a small add-on at best;
  action space and cameras must match exactly or it hurts. No Isaac-to-MuJoCo evidence found.
- Isaac Lab ships `Isaac-Deploy-GearAssembly-UR10e-2F140-v0` (UR10e + Robotiq 2F-140, NVIDIA reports zero-shot
  sim-to-real). Closest public env to the event's robot.
- Isaac Lab on Modal is documented (modal.com/docs/examples/isaac_lab; image nvcr.io/nvidia/isaac-lab:3.0.0-rc1, L40S;
  first launch compiles shaders for minutes). Isaac Sim docs: GPUs without RT cores (A100, H100) not supported for
  rendering, so render on L40S. Modal prices (search snippets, recheck): H100 ~$3.95/h, A100-80 ~$2.50/h,
  L40S ~$1.95/h, L4 ~$0.80/h.

## UR12e + Robotiq 2F-140 "twin" (agent 2; primary pages unless marked)
- No public UR12e physics model. UR's own DH page lists "UR10e/UR12e" as ONE parameter set, and the ROS description
  gives UR12e link masses 7.369, 13.051, 3.989, 2.1, 1.98, 0.615 kg: use UR10e assets with UR12e limits.
- UR12e limits (UR ROS description, rolling): speed 120 deg/s base and shoulder, 180 deg/s elbow and wrists; effort
  330/330/150/54/54/54 N m. Payload 12.5 kg, reach 1300 mm, repeatability +-0.05 mm (UR product page).
- Isaac Lab: UR10e_ROBOTIQ_GRIPPER_CFG (UR10e + 2F-140); arm stiffness/damping 1320/72.66, 600/34.64, 216/29.39, no
  speed or effort limits set. NVIDIA forum (14 Nov 2025, closed Apr 2026 without a fix) calls the 2F-140 asset
  "unusable as provided": grasps depend on solver settings; workarounds: 120+ physics steps/s, velocity-driven finger.
- Real UR command path: servoj(q, a, v, t, lookahead_time 0.03-0.2 s, gain 100-2000). One informal forum measurement:
  ~34 ms delay at lookahead 0.03, gain 1200. Lag at default settings likely more (unverified, no measurement found).
- 2F-140: stroke 140 mm, force 10-125 N, closing speed 30-250 mm/s (Robotiq product sheet, via snippet).
- What a better twin could add: speed and effort limits, a command delay of 1 to 3 policy steps, gripper closing
  speed. What it cannot add without the real robot: the actual servoj lag, friction, calibration offsets, cameras.
- Conclusion: the organisers' sim decides the sim score, so a better twin cannot raise it. For the real final the
  useful part is robustness training: random action delay of 1-3 steps and gripper-speed variation, if their sim
  lets us add them.

## Open
- Not measured: SmolVLA and pi0.5 inference time with 4 images on an H100; offline load of pi0.5 with its tokenizer.
- Our local UR10e (Menagerie f3b6013): kp 5000, kv 500, force 330/330/150/56/56/56, no speed limit.
