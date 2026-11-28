---
license: apache-2.0
library_name: lerobot
tags:
- lerobot
- smolvla
- robotics
- reality-check
base_model: lerobot/smolvla_base
datasets:
- w3joe/reality-check-dataset
---

# DAVE policy (Reality Check hackathon, London, 28-29 Nov 2026)

SmolVLA fine-tuned from `lerobot/smolvla_base` (Apache-2.0) on the organisers' Reality Check dataset
(`w3joe/reality-check-dataset`, revision v3.0, MIT per the event rules): 90 episodes, UR12e + Robotiq 2F-140,
wrist/left/right cameras at 640x360, 20 Hz. Actions are absolute next joint positions + gripper (0 closed, 1 open).

Layout: the LeRobot checkpoint at the root; `smolvlm2/` holds the configuration and tokenizer files of
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (Apache-2.0), so the policy loads offline. The backbone weights are part
of `model.safetensors`.
