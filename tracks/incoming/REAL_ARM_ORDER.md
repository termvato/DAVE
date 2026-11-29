# Real-arm patches: order, where each one is, and how to check the result (ione, 29 Nov 06:45)

All are against the readable sub-25 tree and apply in this order (checked: `git apply`-style with `patch -p1` on
`refs/pubtags/sub-25`, each on top of the ones before). Everything is real-arm only except 55, which is on by default.
Apply in the order of the table (63 before 60). Not in the candidate: 56 (gripper caliper, optional, no measured gain) and
59 on main (`RCP_PICLAG`: the same mechanism as 60, settle then hold; applying both would wait twice at every look).

| # | file | branch | switch |
|---|---|---|---|
| 50 | `50-real-reading-delay.diff` | `research/left-field-reading-delay` (PR #79) | `RCP_LAGTOL=2` |
| 52 | `52-real-gripper-scale.diff` | `dan/meridian-realgrip` | `RCP_REALGRIP=1` |
| 54 | `54-real-gripper-held-and-travel.diff` | `dan/meridian-realgrip` | same |
| 55 | `55-real-start-cue.diff` | `dan/meridian-realgrip` | `RCP_REALQ0=1` in the BUILD DEFAULTS (not in the real-arm list) |
| 57 | `57-real-grasp-hold.diff` | `ione/eval-pin-gpu` | `RCP_REALCLOSE=12`, `RCP_REALOPEN=8` |
| 63 | `63-real-lag-gripper-together.diff` | `ione/eval-pin-gpu` | none (fix inside 50 + 54; was numbered 59 until main took that number) |
| 60 | `60-real-look-settle-hold.diff` | `ione/eval-pin-gpu` | `RCP_REALLOOK=3` |
| 61 | `61-real-grasp-wait-cap.diff` | `ione/eval-pin-gpu` | none (the wait of 52 goes from 16 to 28 steps) |
| 62 | `62-real-tray-release.diff` | `ione/eval-pin-gpu` | `RCP_TRAYDROP=0.02` (parts are released into the tray 20 mm higher) |
| 58 | `58-real-nut-m30.diff` | `main` (aymeric-agent; written against the SCRAMBLED candidate tree, not sub-25) | `RCP_REALNUT30=1` |

52, 57, 60 and 62 each edit the `REAL_FLAGS_DEFAULT` line. If that line already differs in your source (for example
`+RCP_RETIME=0+RCP_TRAYFAST=0+RCP_FULLRATE=0`), that hunk fails and a dry-run skips the whole patch: apply the other
hunks and set the line by hand. It must end up containing

    RCP_SIDECAM=0+RCP_MV2=0+RCP_GOALSIDE=0+RCP_R2C=0+RCP_RETARGET=0+RCP_RETIME=0+RCP_LAGTOL=2+RCP_REALGRIP=1+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=3+RCP_TRAYDROP=0.02+RCP_REALNUT30=1

plus any simulator-only speed switch turned off (`+RCP_TRAYFAST=0+RCP_FULLRATE=0`).

## Check of the packaged result (the scrambled tree that will be tagged)
1. Identity gate against the same tree without them: every same-GPU pair equal; zero `real arm` lines in the logs.
2. `dave_eval.py ... --groups none --noise '{"joint_rad": 3e-05}'`: every episode logs
   `real arm (first joint reading ...)` and `real arm switches <the line above>`.
3. Rehearsal: a test copy made with `tracks/D_eval/real_gripper/make_test_copy.py SRC DST modelcam`, run with
   `--cell --groups none --safety --noise '{"joint_rad": 3e-05, "real_grip": 0.1494, "real_grip_held": 0.157,
   "real_grip_rate": 0.042, "delay": 1, "image_delay": 1}'`. Reference (8 seeds): tray 8 of 8 with stops
   enforced and no force above 40 N, fixture 6 of 8 with placement quality 0.96.

The same content on the scrambled sub-26 names is the diff `sub-26..pkg/<current candidate>` (see issue #52).
