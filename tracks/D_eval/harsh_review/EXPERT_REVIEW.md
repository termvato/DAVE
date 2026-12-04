# Track B expert as shipped in sub-12: step budget, precision, robustness (reviewer agent, Sat 28 Nov 2026, 18:20 to 18:57 London)

Read-only review; nothing was run or edited. Three findings matter most: a bolt transit that ignores the safety box
explains most true-state "no plan" failures, heavy bolts turn 2.5 times slower than needed on an assumption that was
never actually tested, and the M30 precision loss has a concrete cause.

Limits: step savings are estimates from code and phase logs, not runs. The logs are build 6 (O) and the first
sub-12 dev run of the review (X). Daniel's main session re-read the three top claims in code and counted the
safety-plane detours on the sub-12 stratified runs (see `docs/reviews/review_20261128_1900_harsh.md`, section 3).

**Tags:** `[c file:line]` read in code, `[m log]` measured in log, `[i]` inference.

Code files (in `rcpolicy/` on `submit`, sub-12): E = `bexpert/experts.py`, S = `bexpert/skills.py`,
L = `bexpert/expert_lib.py`, T = `twin.py`, C2 = `c2plan.py`, A = `agent.py`,
TT = `reality-check-contestant-pack/reality-check-practice/engine/rc_engine/tasks/tabletop.py`.

Logs: O = `tracks/D_eval/results/oracle_build6.json`, X = `tracks/D_eval/results/exp-base_dev_r4_182851.json`,
V = `tracks/B_data/logs/survey_enforce_v10.txt`,
R = `tracks/B_data/referee_runs/20261128_154406_expert_rot0.049_full.json` and its rot0.02 and rot0.035 siblings.

## 1. Step budget

| Path | Phases in order: speed, waits | Steps |
|---|---|---|
| Every pick (`grasp`) | joint move to 9 cm above at 0.049 rad/step [c E:134]; 3 cm at v_free [c E:140]; 4 cm at 0.25 m/s, 2 cm at 0.08 [c E:143-150]; `settle(0.003,6)` [c E:163]; `hold(7)` close [c E:165]; lift | approach 29-45 from HOME [m O], 16-31 after a close look [m X]; descend 13-16; close and lift 10-14 [m O] |
| Lying bolt | tray: top-down, yaw mod 180 deg [c E:248], lift 8 cm at 0.25 [c E:394]. Hole: 15 deg tilt, two flips [c E:702-705], lift 5 cm at 0.25 [c E:729] | |
| Standing or leaning bolt | tray: upper-shank grasp, carried plumb [c E:254-271, 341-351]. Hole: lay down first: pick, 3 cm at 0.25, tilt joint move, 3 cm at 0.25, `hold(4)`, lift, `hold(6)` [c C2:36, 100-107]; checkpoint `hold(4)` [c T:206]; `hold(4)`, 10 cm lift [c A:751-753]; new survey | lay-down plan 79 [m X] |
| Nut | flat: yaw mod 60 deg [c E:523], lift 5 cm at v_free [c E:529]. On edge: joint move, 3 cm down, push 63-73 mm at 0.08 [c S:517-520], lift, `hold(6)` [c S:522], same checkpoint holds, survey | push 16-18 [i] |
| Washer | current yaw, no wrist turn [c E:402]; lift 8 cm at 0.25 [c E:406] | 35 + 15 + 14 [m O] |
| Tray place | up at v_free, `settle(0.03,6)` [c E:205-206]; across with yaw turn [c E:207]; `settle(0.03,6)` [c E:209]; 9 cm at 0.25, last 6 cm at 0.06 [c E:210, C2:129]; `hold(4)` [c E:365] | descent 28 [i]; task 111-134 [m O], 101 for B alone [m V] |
| Bolt insert | up to z 0.32, `settle(0.03,6)` [c S:195-196]; joint move at 0.049 (M16) or 0.02 rad/step (M24, M30) [c S:313-314, 198]; `servo(0.002,30)` [c S:354]; straighten at 0.25, `servo(0.002,30)` [c S:376-378]; 6 cm at 0.25 [c S:381]; `servo(0.001,40)` [c S:383]; guarded 3-6.5 cm at 0.08, up to 2 centring moves at 0.02, `settle(0.001,10)` [c S:267-276, 393]; `hold(4)`, `hold(2)`, back out at 0.25 [c E:225, S:411-414] | M16: transit 43, straighten 22, insert 20, release to next goal 15 [m O]. Plan: M16 154, M30 193-205, M24 204-272 [m O] |
| Nut in pocket | tray-style transit, 4 cm at 0.25, 2 cm at 0.08 [c E:552]; `settle(0.002,8)` [c E:553]; `hold(4)` [c E:555] | plan 80-113 [m O] |
| Washer over hole | up, `settle(0.03,6)`; across; `settle(0.002,20)` [c S:616-619]; 3 cm at 0.25; `settle(0.001,10)`; 2 cm at 0.08; `settle(0.001,10)` [c S:634-638]; `hold(4)` [c S:640] | transit 35-38, seat 26-27 [m O] |
| Washer on standing bolt | same, plus `settle(0.001,20)` and 10.4 cm at 0.08 down the shank [c S:625-628] | descent 26 [i] |
| Bolt through washer | washer over hole, then bolt insert with `on` [c E:1034, 1045-1051] | sum of both |

Removable, steps per occurrence:
- **Heavy-bolt joint move 0.02 to 0.049:** M30 about 35, M24 60-80 [i]. M16 plans are 39 and 84 steps shorter than
  M30 and M24 [m O]. The rot0.02 / 0.035 / 0.049 runs used only the M16 task and gave an identical 349.8 steps, so
  they tested nothing [m R].
- **Waits:** the two washer `settle(0.001,10)` run to their cap and `settle(0.002,20)` takes about 13 [i from m O].
  Savings: washer 28, insert servos and settles 20-25, on-bolt 17, pick settle 4.
- **Tray:** the held part goes only 6 mm below the wall top [c E:340]. Releasing 8 mm above it with no slow zone
  saves 17 [i].
- **Free moves:** v_free 1.2 is split in three by the flange cap, so lines run at 13-20 mm/step instead of 26, and
  joint moves are halved [c L:350-369, T:543-549]. Saves 6-12 per goal [i].
- **Small trims:** approach height 6 to 3.5 cm without the extra 3 cm [c E:129-131] saves 4-6; on-bolt descent at
  0.25 until 15 mm above the head saves 15; duplicate checkpoint holds save 8 [i].

"Released" needs no retreat: it means no robot contact, then 6 steps [c TT:1632-1642, 2178-2183]. Everything after
the last release is free; non-final goals pay about 15 [m O]. Grasp yaw is already chosen mod symmetry; the costly
rotation is the insertion transit.

## 2. Precision

- **Bolt release:**
  - Lowering: head-up, until the fingers are 4 mm above the top face, tip depth capped at 0.75 L [c S:338-345].
  - Centring: the midpoint of tip and bearing face is centred from true state [c S:394-395].
  - Open: instant, to 57 mm (SK_RELN=0) [c S:283-286, 410].
  - Afterwards: no recentre (SK_RECENTRE=0); B's reseat is unreachable [c S:481, E:889].
  - Result: the bolt free-falls, M30 at least 25 mm, M24 about 23, M16 about 31 [i].
- **Why M30 ends off axis:**
  - (a) Its head corners (26.6 mm) are wider than the chamfer mouth (25.5 mm), so nothing centres it; M16 and M24
    sit 4.1 and 1.2 mm down the cone [c TT:1428-1432]. Past about 1 mm a corner drops onto the cone and pushes the
    bolt to the bore wall (2.5 mm, Q 0.2) [i]. Seen: Q 0.88, 0.62, 0.22, 0.18 [m X].
  - (b) Quality is the minimum over the 6 hold steps [c TT:2178-2182], which start while the bolt still rocks (rest
    is 0.08 m/s). M30 scores 0.88 when a nut follows and 0.66-0.76 when it is last [m V].
- **Fixes [i]:**
  - SK_RELN=8: guided slide, and the hold starts on a settled bolt.
  - SK_DMAX 1.0: fall drops from 25 to about 17 mm.
  - SK_C30 about 0.113: the pads hold the head above the bearing face and set it down from 2-4 mm.
  - Pre-open at least 65 mm: it is now 50 against head corners of 53 [c E:727].
- **Entry:** the "pre" pose has the M30 tip 35 mm inside the hole, reached at 0.25 m/s before the slip correction
  [c S:58-60, 308-312, 381-390].
- **Nut:** released 2 mm above the pocket floor at the commanded centre, unguarded, 2.5 mm play [c E:538-555]. True
  state Q 1.0 [m V]; via cameras it stays on the side of the estimate error, Q 0.81-0.98 [m X].
- **Washer:** dropped 7 mm over a hole and 6 mm onto the bolt head [c E:58, 1015, 1037]. Q 0.83 on the M30 hole
  (4.5 mm ledge) and 0.85 on the bolt [m V]. Release at 1.5-2 mm instead.

## 3. Robustness

- **Main bug:** skills `plan_transit` never checks the safety box [c S:75-111, 151-189]. B's original used `goto`,
  which C's wrapper checks [c E:825, T:514-522].
  - Both transit options reorient near the pick.
  - Bolts at y -0.45 to -0.55 (public task, swap seeds [c TT:388]) stop on plane:right in "transit": 11 of 72
    true-state episodes [m O].
  - The newest build recovers by relocating: a 287-step plan, 558 against 366-389 steps [m X].
- **Zero clearance:** held-part sweeps accept grazing; only penetration over 1.5 mm counts, while `goto` keeps 10 mm
  [c S:98, L:220].
- **Unchecked lines:** lines are not box-checked (RCP_LINEFIX off) [c T:571], and `approach_from_above` ends in an
  unchecked line [c E:134-137]. `_BOX` front is 0.93 but parts spawn to x 0.95 [c T:482, TT:191].
- **Grasp search:** "no feasible tilted bolt grasp" for an M30 at (0.61, -0.25), retried 3 times identically
  [m X; c E:1069-1087]. The pick flip is chosen by least rotation, not insertion cost [c E:705].
- **Leaning bolts:** skills `bolt_grasp_pose` returns the colliding pose if no raise clears [c S:667].
- **Harness, not expert:** two of the true-state "failures" in the oracle test are harness bugs.
  - Washer on bolt 0/4 is `OraclePerceiver` without `refine` [m O; c A:642].
  - Nut-first: 2 of 4 met both goals in the wrong order [m O].
- **Inert code:** guarded seat, compliance and spiral never fire in the open-loop twin [c S:20-22, A:663].
- **Outside public ranges:**
  - Pad heights assume parts on the table [c E:250, 404, 699].
  - Bolt sizes are keyed on exact lengths [c S:50-55].
  - Relocation spots are fixed, with a 0.12 m fixture keep-out against a 0.17 m half-diagonal [c T:622, 660].
  - The twin holds 4 parts at most [c T:72].
- **Dead or odd:** `servo_max_high` in SPEED_PROFILES does nothing [c A:505-506, E:832]. Speed search offers cap
  0.55 but rejects peaks of 0.53 or more [c A:545].

## 4. Ranked changes

The judge sets no env, so every SK_ or RCP_ knob below must become a code default.

1. **Box-aware transit.**
   - Change: add the plane and J1/J3 test to `held_hits`; add an option "carry across at lift height in the pick
     orientation, rotate above the hole, line down" [S:151-189].
   - Gain: removes the 11/72 no-plan episodes [m O] and the relocation detour, 100-190 steps on swap-seed public
     episodes [m X].
   - Risk: low. Effort: 2 h.
   - Test: oracle mode on hd_two_bolts, hd_b30_thru_w33, hd_b30n36_nf, hd_bn_var, hd_wbn_three, 4 seeds each,
     expecting zero plane:right; camera on public bolt+nut, 8 odd seeds, expecting no "relocate" lines.
2. **Heavy-bolt rotation step 0.02 to 0.049** [S:314; also E:981, 983].
   - Gain: 35-80 steps per M24 or M30 insertion, about +1 to +4 points each [i].
   - Risk: low to medium (bolt turning in the grip; the straighten loop corrects). Effort: 0.25 h.
   - Test: B's survey (true state), g_b24_hole*, g_b30_hole*, g_b30_thru_w33, g_b24n30, hd_bolt_stand_tray,
     16 seeds, at 0.035 and 0.049; keep if success is equal and Q within 0.02.
3. **M30 set-down.**
   - Change: SK_RELN=8 and SK_DMAX=1.0 first, then SK_C30 0.113 with pre-open at head corners plus 12 mm [E:727].
   - Gain: Q 0.71 to 0.88 or better in true state, +4 to +6 points per M30 hole episode [i]; cameras are at 0.48
     now [m X].
   - Risk: medium (new grasp point). Effort: 0.5 h for knobs, 1.5 h for code.
   - Test: g_b30_hole, g_b30_hole_d16, g_b30n30_nf, g_b30_thru_w33, 16 seeds per setting; then dev camera, 8 reps.
4. **Cut waits.**
   - Change: S:619 to `settle(0.01,3)`; drop S:635; S:638 and S:276 to `settle(0.003,3)`; S:354 and S:378 to
     `settle(0.01,3)`; S:383 to `servo(0.002,12)`; drop E:163; E:553 to `settle(0.004,3)`.
   - Gain: 28 per washer, 20-25 per insertion, 4 per pick [i].
   - Risk: low to medium (Q). Effort: 1 h.
   - Test: g_w33_m16, g_w33_m24, g_w33_m30, g_w33_on_b30, g_b16_hole, g_b24_hole, g_n30_pocket, 16 seeds, Q within 0.02.
5. **Tray release above the wall.**
   - Change: drop = wall height + 8 mm for lying parts [E:340]; tray slow zone off [C2:129].
   - Gain: 17 steps per tray place, +1.5 to +2 points [i].
   - Risk: low. Effort: 0.5 h.
   - Test: bolt_to_tray, g_b16_tray, g_b24_tray, g_n36_tray, hd_tray_three, 16 seeds, normal and enforce.
6. **Run at the flange cap.**
   - Change: v_free = cap minus 0.02 in the base and speed profiles [E:36, A:504-508]; retime joint moves to the
     cap instead of halving [T:532-549].
   - Gain: 6-12 steps per goal [i].
   - Risk: low to medium (0.6 m/s stop). Effort: 1 h.
   - Test: 6 dev tasks, 8 reps, safety on, expecting no speed:tcp stop and twin peak under 0.55.
7. **Washer heights.**
   - Change: washer_drop 7 to 2 mm [E:58]; on-bolt 6 to 1.5 mm [E:1015]; descend at 0.25 until 15 mm above the
     head [S:628].
   - Gain: Q 0.83-0.85 to about 0.95, +2 to +3 points, and 15 steps [i].
   - Risk: low to medium (touching the base bolt fails the goal). Effort: 0.5 h.
   - Test: g_w33_m30, g_w33_on_b30, hd_w33_hole_dec, hd_w33_on_b30, 16 seeds.
8. **Insert geometry.**
   - Change: "pre" pose always 15-20 mm above the mouth [S:312]; slow only across the mouth; fold the straighten
     into the high-to-pre line.
   - Gain: fewer wall-leaning M24 and M30 via cameras, 10-15 steps [i].
   - Risk: medium. Effort: 1.5 h.
   - Test: B's skills bench with SK_SEATNOISE=2 [S:698-713] on g_b24_hole and g_b30_hole, 16 seeds; then dev
     camera, 8 reps.
9. **Pick trims.**
   - Change: approach_h 0.06 to 0.035, no extra 3 cm [E:129-131], close_steps 7 to 5, lift at v_free.
   - Gain: 8-12 steps per pick [i].
   - Risk: low to medium (clutter). Effort: 0.5 h.
   - Test: all single-part g_* tasks, 16 seeds.
10. **Checkpoints.**
    - Change: drop one of the T:206 and A:751 holds; stop the topple push once the nut is flat [S:520]; go to a
      close look at the predicted pose instead of a full survey.
    - Gain: 8 to 30 steps per topple or lay-down [i].
    - Risk: low for the holds, medium for the survey skip. Effort: 0.5 h and 2 h.
    - Test: hd_n24_edge_2dec, hd_b30_stand_d24, 8 camera reps.
11. **Transit shape.**
    - Change: try a direct joint move from the lifted pick to the high pose first; pick the flip by transit cost
      [E:705]; add 6 mm clearance in `held_hits` [S:98].
    - Gain: 8-20 steps per insertion [i].
    - Risk: medium. Effort: 2 h.
    - Test: g_b*_hole*, 16 seeds, check force peaks.
12. **Touch-centring with real joint lag.**
    - Change: run insert and seat live (LiveRun), probe both directions in the bore or pocket, release at the
      midpoint.
    - Gain: Q near 1 via cameras for M30 and nuts, +5 to +10 points on those episodes [i].
    - Risk: high. Effort: 4 h or more.
    - Test: dev camera on g_b30_hole_d16, g_n24_pocket_d36, syn_nut24_pocket, 8 reps.
