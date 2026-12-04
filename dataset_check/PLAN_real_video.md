# Real recordings: clean-up and variations (Dan, Sat 28 Nov 2026)

Owner: Dan. Role line in docs/team/TEAM.md: "real-video variations (SAM 3 masks, backgrounds, props) for the real-arm final".
Status at 13:50 UK: stages 0 to 4 DONE, datasets are on Hugging Face. Stage 5 (training check) dropped: this
track makes datasets only. The plan below is kept as written; what was actually built differs as follows.

## What exists now [measured]
Five private dataset repos in the Hugging Face org `DAVE-realityhack`, each LeRobot v3 with tag `v3.0`, the same 90
episodes, order and frame counts as the source (every video file checked, 0 mismatches):
| repo | pixels |
|---|---|
| `rc-real-clean-v1` | original |
| `rc-real-nopeople-v1` | people painted out of all three cameras |
| `rc-real-nopeople-var1-v1`, `-var2-v1`, `-var3-v1` | people-free, plus one lighting change per episode shared by all cameras, and for left/right one small turn (1.5 deg), zoom (3 %) and shift (10 px) per episode |

Table changes in all five: gripper reading and command divided by 0.8 and clipped to 1 (open = 1.0 like the sim, so
set `DAVE_GRIP_IN_SCALE=1`); instructions reworded per episode in the sim's phrasing (22 sentences); statistics
recomputed; `meta/dave_episodes.csv` (human demo or policy rollout, part, seat, starts at home) and
`meta/dave_keep_episodes.json`. No episodes were deleted, no goal images added, no idle frames trimmed.

How people are removed: YOLO11x-seg person masks (SAM 3 needs manual approval on Hugging Face, so it was not used),
grown by 6 px. Left and right cameras: one background image per episode (that episode's median of the frames where
nobody covers the pixel; where a person is there a quarter of the episode or more, a median over nearby episodes).
Wrist camera: blurred fill from the surrounding pixels. Background swaps (random textures) were NOT built.

Known problems (from about 30 before/after frames, not every frame):
- In the 59 hand-guided episodes the gripper is partly missing wherever a hand covered it. The 31 policy rollouts
  are clean.
- A part can reappear at its start position where an arm covered that spot.
- A few fingertips at the frame edge are missed; a blurred patch at the right edge of the right camera in some
  episodes; a faint ghost in episode 59, left camera.
- Load-tested 14:40 UK [measured]: all five open with LeRobot 0.7.0 at revision `v3.0` and decode frames from all
  three cameras. Before 14:35 the `v3.0` tag of var2 and clean pointed at an older upload: re-download if fetched earlier.

Code: `tracks/E_real_video/modal_real.py` and `rv_lib.py`. Data also on Modal volume `rc-real` (Dan's workspace).

## What this is for, and what it is not
- The real dataset (`w3joe/reality-check-dataset@v3.0`, 90 episodes) mainly helps the **real-arm final**. The team
  research (`docs/research/research_synthetic_20261128.md`, rows 9 and 10) expects only a small effect on the sim score and says
  real frames should be at most about 10 % of training, ideally 1-5 %.
- So this track is time-boxed, and every stage ends in something usable. It never blocks Track A or B.

## What the videos actually show (3 preview frames looked at, not the full set)
- People are **bystanders in the background**: sitting or standing behind the table in the left camera, legs at the
  edge of the right camera, feet at the edge of the wrist camera. In the three previews nobody is holding the arm.
- The dataset README says a "hand-guiding" audit (people physically moving the robot) is still pending on their side.
  So some episodes may show a hand on the arm. Stage 0 finds out.
- Left and right cameras are on tripods and do not move. The wrist camera moves with the arm.

## Stages
| # | stage | output | time | needs |
|---|---|---|---|---|
| 0 | **Look at every episode.** Contact sheet per episode (first, middle, last frame x 3 cameras), then tag: people in frame, hand on the arm, human demo or policy rollout, fails, off-home start | `episodes.csv` | 1 h | Modal CPU |
| 1 | **Clean copy, pixels untouched** (see "Clean copy" below) | dataset `rc-real-clean-v1` | 1-2 h | Modal CPU |
| 2 | **Masks.** SAM 3 with text prompts, tracked through each video: `person`; and the keep-set `robot arm`, `gripper`, `blue fixture`, `bolt / nut / washer`, `table` | mask videos per camera | 2-3 h | Modal GPU |
| 3 | **Remove people.** Tripod cameras: paste a clean background plate (median of frames with nobody there) under the person mask. Wrist camera: fill the masked edge region from the same frame's surroundings | dataset `rc-real-nopeople-v1` | 2 h | Modal CPU |
| 4 | **Variations.** Swap what is behind the keep-set for random textures, still images and sim `real_cell` renders; tint the table. Lighting and small camera shifts are applied at training time, not baked | masks stored with the dataset + a training-time compositor | 2-3 h | Modal GPU for a first training check |
| 5 | **Check it helps** before anyone relies on it (see "How we judge it") | a table in this folder | 2 h | Modal GPU |

Order of value: stage 1 is useful to Track A on its own. Stages 2-3 are the "remove the human" idea. Stage 4 is the
"derived datasets" idea. If time runs out, stop after any stage.

## Clean copy (stage 1), from the findings in `README.md` here
- Drop or flag: failed episodes, the ten that do not start at home (59, 60, 61, 69, 71, 76, 78, 79, 80, 87), and any
  with a hand on the arm. Keep a column for human demo vs policy rollout (59 vs 31 per the dataset README).
- Gripper: divide the reading by 0.8 and clip to 1, so "open" is 1.0 as in the sim. Keep the raw value in a second
  column. Same convention as `GRIP_IN_SCALE` in Track A.
- Instructions: replace the three fixed sentences with phrasings from the sim's public pools, naming the part that is
  actually in the episode (the annotations list bolt, hex nut, washer or small nut).
- Goal images: add the last frame of each episode per camera as `goal.wrist / goal.left / goal.right`. This is an
  approximation: the sim's goal views show the finished scene with the arm parked; the real final gives photos of
  the finished real scene.
- Trim idle frames at the start and end (8.8 % of frames are idle overall).
- Leave joint actions as they are (next measured position).

## Choices made, and why
- **Background plate, not generative inpainting, for removing people.** The tripod cameras are static, so a median
  plate is exact, cheap and does not flicker. The team research advises against per-frame generative edits of robot
  frames (flicker, parts or gripper painted over).
- **Random textures first for backgrounds**, FLUX stills as an extra. The research cites GreenAug and RoboEngine:
  plain random backgrounds did as well as or better than generated ones.
- **Masks stored, compositing at training time.** One set of masks gives unlimited variations without multiplying
  an 11.8 GB dataset. A baked copy is only made if Track A's loader cannot composite on the fly.
- **Lighting and camera jitter reuse `pre_event/augment.py`**, which already applies one lighting draw per episode
  to all views and the goal image, and a separate small shift, zoom and rotation per camera.
- **Possible shortcut for the robot mask:** render the arm's silhouette from the recorded joint angles with the
  calibrated cameras in the engine's `cell.json`. Exact where the calibration is good, but the pack says the side
  camera poses are provisional (a few cm), so SAM 3 is the default and this is a cross-check.

## How we judge it (stage 5)
No real arm is available before the final, so use two proxies, same seeds and script for every variant:
1. Sim score in the `real_cell` room on the public tasks (Track B referee), for SmolVLA trained on sim data plus
   (a) raw real, (b) clean real, (c) clean real with variations, at the same real share.
2. Action error on held-out real episodes that no variant trained on.
Keep a variant only if it is not worse on 1 and better on 2.

## Not doing
- Per-frame FLUX or video-model editing of robot frames.
- Masking or "un-randomising" images at test time (the research found it the worst variant).
- Anything that changes joint data beyond the gripper rescale.

## Open decisions
- [DECISION] Time box for this track before Dan switches to helping elsewhere (suggest: stages 0-1 today, 2-3
  tonight on Modal, 4-5 only if 0-3 are done by Sunday 09:00).
- [DECISION] Where the derived datasets live: private or public under the `DAVE-realityhack` Hugging Face org.
- [CHECK] Track A: can its training loader take a mask per camera and composite at training time, or is a baked
  copy needed?
- [CHECK] Modal workspace: Dan's is separate from Vato's, so the datasets move between them through Hugging Face.
