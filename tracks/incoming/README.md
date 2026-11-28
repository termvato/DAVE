# Incoming: finished changes waiting to go into the lead's build

**Why this exists.** The policy source lives in the lead's Track C trees, which are not on origin, and packaging
replaces the content of `submit` with each build. Changes that Daniel's sessions merged into `origin/submit` by hand
(PR #4, #5, #11, #16) therefore never reached sub-15 to sub-20 [checked on the public tag sub-20, 21:10 London]. This
folder is the one place where finished, measured changes wait, in a form that goes onto the newest build with one
command. `origin/submit` is no longer used for this: it has diverged from the lead's packaging line since 17:20
(sub-14 + those four PRs). Do not package from it and do not add to it.

## Lead / Track C integrator: taking them (one command, before the gate)
In the build's policy repo (the folder that holds `rcpolicy/`), with `DAVE` = a checkout of main:

    for f in $DAVE/tracks/incoming/[0-9]*.diff; do patch -p1 -s -f --dry-run < "$f" > /dev/null && patch -p1 -s -f < "$f" && echo "applied $f" || echo "SKIPPED $f"; done

Then build and gate as usual; the gate decides. Each patch touches different files, so they apply in any order and
any one can be left out. A patch that no longer applies is skipped, not half-applied: say so on issue #18 and it gets
re-ported. The same content as commits: `git fetch origin incoming`; `origin/incoming` = the newest public build +
one commit per patch.

Please answer on issue #18 in one line ("Lead: took 01 and 02 in build 18"). A patch that is in a public build is
removed from this folder.

## The list (base: sub-20 = build 17)
Our side measures on Modal with the gate settings (stratified seeds, 8 reps, wide extras, normal and safety stop
enforced) against the plain build on the same seeds. Blind and sealed are not run: those sets are only on Vato's
machine. Two runs of one build differ by about two finishes or half a proxy point per set.

| | plain sub-20 | + 01 | + 01 + 02 | 01 to 04 |
|---|---|---|---|---|
| dev, normal | 90.84 (140/144) | 91.79 (140) | 91.78 (140) | 91.41 (139) |
| dev, enforced | 90.30 (139) | 91.83 (140) | 91.93 (139 of 143) | 91.75 (140) |
| hard, normal | 84.79 (134/144) | 86.39 (135) | 86.38 (135) | 86.33 (135) |
| hard, enforced | 85.58 (136) | 85.97 (134) | 85.88 (134) | 86.32 (135) |

| id | what | files | measured | waiting since |
|---|---|---|---|---|
| 01 | **Take this one.** Expert speed: heavy bolts turn at 0.049 rad per step, `v_free` 0.50 (two lines) | `bexpert/experts.py`, `bexpert/skills.py` | sub-20 + 01 against sub-20, 288 scenes: steps 389 -> 363 (-6.7 %), precision 0.881 -> 0.888, finishes 275 vs 274, points per episode +1.4 +- 1.3 (enforced +1.0 +- 1.3). Expert alone with true poses, 420 scenes: the same 338 finish, steps 241 -> 221, precision 0.946 -> 0.945. Watch item: the M30 bolt at the 0.049 turn (`review_20261128_1900_harsh.md` section 9); `SK_ROTSTEP=0.035` is the fallback, no code change | sub-15 |
| 02 | Withdrawn. Seats already met at a planned stop count as placed | (`agent.py`, `twin.py`) | No effect on sub-20: 01 + 02 against 01 alone, the same 275 scenes finish and points differ by -0.02 +- 0.12. The lead's own bookkeeping since sub-16 covers it (on sub-14 it took `hd_wbn_three` from 2 to 4 of 8 up to 7/8). Removed from the folder | - |
| 03 | Rule parser: seat named before the part, size word after "two bolts / nuts" ("the smaller one"), "littler" (PR #5) | `normalise.py` | Its own tests (PR #5): off-pool hard wordings parsed 66 of 74 instead of 28, held-out 301 of 312 instead of 299, nothing broken. Simulator on the gate sets: neutral, as expected with their mild rewording (01 to 04 against 01 + 02: 274 vs 275 finishes, points -0.2 +- 0.6). Take it for hidden-task wording, not for the proxy | sub-15 |
| 04 | Real arm only, behind `robot.real_cam`: blob filter for tape, glare and gripper fingers (PR #4); fitted wrist camera v2 and nominal fixture (PR #11) | `perception.py`, `robot.py` | Real frames [measured by the real-video session, `dataset_check/WRIST_CAMERA.md`]: parts read within 2 mm instead of 16 mm. Simulator: neutral, as intended (same comparison as 03). Matters only if we reach the real arm, and then a lot | sub-15 |

The tree with 01 to 04 passes the policy's own self-test (ALL PASS, CPU). Result files:
`tracks/D_eval/results/exp-s20*_r8_safe_*.json` (`s20` plain, `s20v` = + 01, `s20p` = + 01 + 02, `s20all` = 01 to 04).
`origin/incoming` = sub-20 + 01, 03, 04, one commit each.

## Our side: landing a change
1. Build it on top of the newest public build. `tracks/incoming/check.sh` prints the newest tag and whether each
   patch here still applies to it; `git fetch https://github.com/termvato/dave-policy.git '+refs/tags/sub-*:refs/pubtags/sub-*'`
   brings the tags into a private namespace of your clone.
2. Measure against the plain build on the same seeds, dev and hard, and run the self-test:
   `modal run tracks/D_eval/dave_eval.py --build exp-NAME --code-dir DIR --hf termvato/DAVE-policy --revision main --set dev --safety --no-post`
   (one Modal app per run: start them 30 s apart, the workspace has an app-creation rate limit).
3. Add `NN-name.diff` here (`git diff BASE CHANGE`, paths start at `rcpolicy/`), a row in the list, and the commit on
   `origin/incoming`. PR to main.
4. Tell the lead: a comment on issue #18 with the numbers (the lead's inbox watcher reads issue comments) and one
   line in Discord.
5. When a new public build appears, run `tracks/incoming/check.sh`; re-port what conflicts and re-measure.

Never push to `submit`, never create a `sub-N` tag, never touch the public repo: those are the lead's and Vato's.
