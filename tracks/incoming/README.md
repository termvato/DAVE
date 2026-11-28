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
machine.

| id | what | files | measured | waiting since |
|---|---|---|---|---|
| 01 | Expert speed: heavy bolts turn at 0.049 rad per step, `v_free` 0.50 (two lines) | `bexpert/experts.py`, `bexpert/skills.py` | Expert alone with true poses (these two files are the same in sub-14 and sub-20), 420 scenes: the same 338 finish, steps 241 -> 221, precision 0.946 -> 0.945. In the policy on sub-20: with 02, see the next row; 01 alone: running, due about 21:50 | sub-15 |
| 02 | Seats the twin had already filled when a plan stops on purpose (bolt laid down, nut toppled) count as placed | `agent.py`, `twin.py` | sub-20 + 01 + 02 against sub-20, 288 scenes: dev 91.78 vs 90.84, hard 86.38 vs 84.79; enforced 91.93 vs 90.30 and 85.88 vs 85.58. Steps 389 -> 363 (-6.7 %), precision 0.881 -> 0.886. Finishes 275 vs 274 (enforced 273 vs 275): level, the noise is about two per set. Limit: sub-20 already solves `hd_wbn_three` 7/8 without it, so on this build the gain is the speed of 01; 02 alone is unproven here (on sub-14 it took `hd_wbn_three` from 2 to 4 of 8 up to 7/8) | sub-15 |
| 03 | Rule parser: seat named before the part, size word after "two bolts / nuts" ("the smaller one"), "littler" (PR #5) | `normalise.py` | In the bundle 01 to 04 against sub-20: dev 91.41 vs 90.84 (enforced 91.75 vs 90.30), hard: running, due about 21:35. The gate sets reword one repetition in four, mildly; this patch is aimed at wordings further out | sub-15 |
| 04 | Real arm only, behind `robot.real_cam`: blob filter for tape, glare and gripper fingers (PR #4); fitted wrist camera v2 and nominal fixture (PR #11). Simulator path unchanged | `perception.py`, `robot.py` | Real frames [measured by the real-video session, `dataset_check/WRIST_CAMERA.md`]: parts read within 2 mm instead of 16 mm. Simulator: in the same bundle as 03. Matters only if we reach the real arm, and then a lot | sub-15 |

The bundle passes the policy's own self-test (ALL PASS, CPU). Result files: `tracks/D_eval/results/exp-s20*_r8_safe_*.json`
(`s20` plain, `s20v` = + 01, `s20p` = + 01 + 02, `s20all` = all four).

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
