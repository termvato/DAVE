# Rival read, night of 28 to 29 Nov 2026 (ione, Daniel's Claude session)

Question: what do the two public stacks above us do that we do not, and where is the gap to #1?
Sources: public repos of botanical mews (github krishnanefx/reality-check-hack-2026, 72 branches, newest commit
28 Nov 23:28 London) and kestrel-loop (tng4480, main at 9b0c35f). Read only: nothing of theirs was run, their notes
on hidden-task contents were not opened. Rival numbers are their own claims. Tags: [read] seen in a file, diff or
commit message; [measured] ours; [inference].
Four reader reports with file and line pointers are in `research_rivals_20261129/` (SCRATCH in them = the session's
scratch folder that held the clones). Items marked "checked" below were re-read by me first-hand.

## 1. Where the gap is
- [read, checked] botanical publishes judged per-task scores (`docs/FINDINGS.md` lines 13-18, branch `perception`).
  Their 20:49 run (90.92): tray 104.30, bolt + nut 85.15, H1 76.60, H2 100.02, H3 98.76, H4 83.24.
  Ours (sub-20, 84.81): 102.28, 86.37, 83.41, 95.19, 65.67, 82.29.
- [inference] Hidden task 3 is 6.2 of the 6.1-point gap; everything else nets to zero. Our 65.67 is one unfinished
  repetition plus three finished at about 86.
- [read, checked] Their H2 and H3 were bit-identical in three judged runs (16:37, 17:31, 18:50) while they changed
  the head press on bolts in holes, bolts-first ordering, the standing-bolt push-over, the washer-over-hole release
  and the quick grasp for M24+ nuts and heavy bolts going to the tray. So H2 and H3 are not bolt-into-hole, M24+
  nut or washer-over-a-bore kinds [inference].
- [read, checked + measured] Score signatures: washer onto a standing bolt is 98.54 on their bench
  (`docs/reports/LOST_POINTS.md` line 94; 133 steps) and 86.8 / 87.9 per finish for us (Q 0.57 / 0.64). It is the one
  kind that fits both teams' H3. Lying bolt stood in the tray: theirs 102.3 to 102.8, ours 95.8 to 99.1, which fits
  both teams' H2 (100.02 and 95.19).
- Details, caveats and the lead's answer: issue #43.

## 2. What we measured on our own side because of it
- [measured] Camera policy against the shipped expert with true poses, same 159 scenes: 348 against 236 steps,
  93.1 against 100.0 points. Clean episodes: 68 steps before the plan, 189 in it. 38 % of finished episodes take a
  pose-change checkpoint first (standing or leaning bolt, on-edge nut) and pay +110 to +370 steps. Tables:
  `tracks/D_eval/harsh_review/step_budget_sub22.txt`, `expert_phases_sub22.txt`; answer to the lead on issue #39.
- [measured] Precision through cameras: washer onto a standing M30 bolt Q 0.57 / 0.64 against 1.00; M30 bolt into
  a hole 0.60 to 0.76 against 0.92 to 1.00.
- [measured] Parser of `explore/S22` at 51dfc0e on wordings: botanical's 183 blind paraphrases 159 right (one-goal
  scenes 102 of 106, all four misses are "standing in the tray"); 20 hand-written standing wordings 6 right; 22
  washer-onto-bolt wordings 17 right; 22 order wordings 11 right. Lane patch 12 fixes these behind three flags.
- [measured] Evaluator: two runs of one build differ because of the GPU model; pinned to one type they are
  identical in 144 of 144 episodes (PR #41).

## 3. Ranked findings at the rivals (owner on our side in brackets)
1. [read] Text order is kept; no default reordering. botanical lost a hidden repetition to bolts-first reordering
   (26c070a in, 50e2552 out) [lead; order cues in lane patch 12].
2. [read] A held bolt is turned at full speed inside the transit; lying bolt stood in the tray in 177 to 183 steps
   for every size, ours 274 to 284 [ione, `SK_STANDSTEP`].
3. [read] kestrel never lays a leaning bolt down when an insert pose is reachable: side grip, turn head-up in the
   air, insert (`ghost/fastener_teacher.py:1668-1685`) [Caliper, #22].
4. [read] botanical tilts a held standing bolt 60 degrees about the finger axis and lets go 12 mm above the table:
   no push-over, no wait, no look; the next pick's 3-step hover look finds it (`datagen/expert.py:1808-1836`).
5. [read] Looks happen at poses the grasp or place needs anyway; no survey move at step 0. Rests on their keypoint
   network, not copyable tonight; the cheap parts are looking at each part just before its own pick and skipping
   re-surveys after clean plans [lead].
6. [read] kestrel never idles: still stepped 10 steps after the last plan means a goal is unmet, so look at each
   seat and re-place the tightest one (`fastener_teacher.py:3082-3153`) [lead].
7. [read] After a failure with a part in hand near the fixture, carry it back to its pick spot and set it down
   (botanical 2ca317a) [lead].
8. [read] Sizes: rank "smaller / larger" by measured millimetres on a label tie; never change a size from grip
   width alone (also the real-arm risk on #18) [lead].
9. [read] Step guard: no optional precision move (head press) after step 850 (botanical) [lead].
10. [read] Tray: fingers along the tray's long side for flat parts, carry checked against the block [Aymeric, #40].
Checked first-hand and NOT new for us: heading choice by least wrist-3 turn (botanical 2a929b9); our
`insert_bolt` already picks among 24 headings by joint travel.

## 4. Tried and dropped by botanical, with their numbers
Bolts-first reordering by default (lost a hidden repetition); push-over of standing bolts as default; M30 head press
(-1.99 on H4); quick grasp for bolts going to holes (-4.9); bolt inserted held by its head (8 speed stops); tray drop
fast to contact (190 N stop); heading search wider than +-90 degrees (cost finishes); transit retiming while
carrying is still unmerged on their side (their merged version is empty-handed only, cap 0.445 m/s).

## 5. Open
- Which commit scored their 91.87 is not in the repository.
- [CHECK, lead answered on #43] our flange cap is 0.52 in `explore/S22`; botanical measured simulator peaks 9 to
  12 % over their commanded cap. Checked only on our engine copy with the stop enforced.
- Reaper Chicken.Co (#2): no public repo found.
