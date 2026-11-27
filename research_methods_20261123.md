# Reality Check hackathon: methods shortlist (web research, 23 Nov 2026)

Web research only, no files written. Pages were read on 23 Nov 2026. "Own" means the authors' own benchmark; nothing below is an independent replication unless it says so.

## Ranked shortlist

1. **Stock LeRobot recipe, rehearsed end to end on both model families.**
   - Evidence, pi0.5: docs give full fine-tune at batch 64, 30k steps, bf16, gradient checkpointing, "sized for a single 80 GB GPU"; LIBERO average 97.5% (own). Expert-only is "less memory, at some cost in success rate".
   - Evidence, GR00T: current LeRobot supports N1.7 only; N1.5 needs `lerobot==0.5.1`, and N1.6 is in Isaac-GR00T's `n1.6-release` branch. The N1.7 recipe is batch 64, 20k steps, relative actions, chunk 16.
   - Sources: https://huggingface.co/docs/lerobot/en/pi05 and https://huggingface.co/docs/lerobot/en/groot (undated).
   - Cost: half a day. Risk: the event's model or version differs.

2. **For pi0.5 on small data, fine-tune the action expert, not LoRA.**
   - Evidence: on a real SO-101, expert fine-tune scored 16/40 at 12 demos and 28/40 at 25, then held near 70%. LoRA scored 4/110 against 130/200 for expert fine-tune. The authors say recipe mattered more than data quantity.
   - Source: https://arxiv.org/abs/2610.37170 (27 Oct 2026; independent of PI, one task, abstract only read).
   - Cost: none. Risk: one community run reported 1.7% with expert-only (model card, single anecdote).
   - LeRobot PEFT does cover pi0/pi0.5 with a 10x learning rate (https://huggingface.co/docs/lerobot/en/peft_training). openpi's PyTorch path has no LoRA; its JAX path needs >22.5 GB for LoRA and >70 GB for full (https://github.com/Physical-Intelligence/openpi).

3. **Cheap pre-flight before each full run.**
   - Evidence: openpi says loss divergence usually traces to bad `q01`/`q99`/`std`. LeRobot pi0.5 fails without quantile stats, and `--policy.pretrained_path` resets `n_action_steps` to 50. NVIDIA's playbook validates with 100 steps (loss 1.07 to 0.63) before the long run.
   - Sources: the pi05 docs and openpi README above; https://build.nvidia.com/playbooks/gr00t/instructions.md (GR00T N1.6, GB300).
   - Cost: 1 to 2 hours of scripting. Risk: low.
   - Save every 2k to 5k steps and pick the checkpoint by simulation rollouts. The SO-101 study found retest noise of about 2 in 10, so use 50 or more episodes.

4. **Success-filtered self-rollouts (rejection-sampling fine-tune).**
   - Evidence: BEHAVIOR 2025 second place perturbed initial poses, kept successes and retrained for 3 rounds, at learning rate 2.5e-6. Validation q-score went 0.192 to 0.224, then 0.345 after the challenge (own; no per-round numbers).
   - Source: https://arxiv.org/abs/2512.10071 (Dec 2025).
   - Cost: a rollout farm, a success filter and task balancing, about 1 day. Risk: uses one of the few runs; gains are modest.
   - pi*0.6's advantage conditioning "more than doubles throughput" on hard tasks (own, real robots, https://arxiv.org/abs/2511.14759), but needs a value function, so it is not realistic in two days.

5. **Scripted or motion-planner demos in simulation, co-trained with the tele-op set.**
   - Evidence: the same team added about 0.4k hours of planner and offline-RL data. A co-training study reports simulation data lifts real performance by 38% on average, even with a visible sim-real mismatch (own, not VLA-specific).
   - Sources: 2512.10071 above; https://arxiv.org/abs/2503.24361 (Mar 2025).
   - Cost: 1 to 2 days per task family. Risk: planner motion differs from tele-op style; mixing ratio not found.

6. **Visual randomisation that prioritises camera pose and table height.**
   - Evidence: zero-shot real success rose from about 4% clean to about 19.5% with either factor alone, and about 30% with all factors. Background and lighting gave about 12 to 14%. Per-frame randomisation beat per-episode.
   - Source: https://arxiv.org/abs/2603.22876 (Mar 2026; OpenVLA-OFT only, own).
   - Cost: low if the simulator exposes cameras; colour jitter is already a LeRobot flag. Risk: not shown on pi0.5 or GR00T.

7. **Chunk execution: receding horizon, then real-time chunking.**
   - Evidence: second place found temporal ensembling scored 0.00 against 0.25 for receding horizon, with horizon 32 best (single task, noisy). The winner executed 26 of 30 actions and inpainted the last 4. LeRobot has real-time chunking, plus a training-time variant via `rtc_training_max_delay`, which is the only delay-randomisation evidence found for VLAs (PI's own paper).
   - Sources: 2512.10071; https://arxiv.org/abs/2512.06951; https://huggingface.co/docs/lerobot/en/rtc; https://arxiv.org/abs/2512.05964.
   - Cost: low. Risk: GR00T docs say to disable it if inference is unstable.

8. **Hand-written recovery rules at inference.**
   - Evidence: the BEHAVIOR winner's "open the gripper if closed on nothing" rule gave a 2.2x q-score on 13 tasks (39 episodes, own).
   - Source: https://arxiv.org/html/2512.06951v2.
   - Cost: hours. Risk: the rules may not be allowed, and may not transfer to the real arm.

9. **Offline ARM64 packaging, rehearsed.**
   - Evidence: flash-attn has no aarch64 wheel upstream and takes about 2 hours to build; the fix pins `flash-attn==2.8.1` with torch 2.10. torchcodec builds from source. Blackwell needs `TORCHDYNAMO_DISABLE=1`. PaliGemma and Cosmos-Reason2 are gated on the Hub. TensorRT engines are per-GPU, so they must be built on the target.
   - Sources: the NVIDIA playbook above; https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/.
   - Cost: 1 day without a GB10. Risk: high if left untested.

10. **Action representation, tested early.**
    - Evidence: second place found absolute joint 0.30 against delta joint 0.00, and removing proprioception gave 0.00 (single task). LeRobot's GR00T recipe defaults to relative actions with the gripper excluded.
    - Cost: one short run. Risk: sources conflict.

## Unknown or disputed

- **GB10 speed:** no pi0, pi0.5 or GR00T figure found for DGX Spark.
  - Closest is Jetson Thor: pi0.5 about 132 ms in PyTorch and 49 ms with TensorRT; GR00T N1.7 about 126 ms and 40 ms at 4 denoising steps (NVIDIA tutorials).
  - A self-reported custom engine claims 44 ms (https://forums.developer.nvidia.com/t/368788, 2 May 2026).
  - The playbook's 3 to 4 s per step is eager mode on GB300.
- **GR00T vision tuning:** Isaac Lab-Arena recommends tuning the visual backbone; a community card says the defaults leave it frozen (search summaries, not checked).
- **Image resolution:** second place saw 0.30 to 0.60 from higher resolution; the winner saw no change.
- **Demo count:** only the one SO-101 study, which plateaued at about 25.
- **Ablations:** the winner states they could not identify which components mattered.
- **Not checked:**
  - Whether LeRobot honours `HF_HUB_OFFLINE` (a third-party blog says it has no offline mode).
  - LeRobot's DAgger strategy details.
  - The pi0.6 "RL token".
  - AgiBot World challenge reports.
  - Co-training results on pi0.5 (2602.12628).
- **LeRobot hackathon winners:** no rigorous write-up found. One Seeed team's blog reports direct sim transfer failed (search summary).
- **Camera calibration mismatch:** no VLA-specific evidence beyond item 6.
