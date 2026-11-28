# Instruction to goals on sub-12: probe of 233 wordings (reviewer agent, Sat 28 Nov 2026, 18:20 to 18:47 London)

Good news first: all 25 public pool lines parse right, the common order words and "nearer / farther the tray or
robot" work, and the goal picture reads holes and pockets reliably. The limit is off-pool wording: it fails often
and silently. Of 233 plausible instructions run through the real sub-12 code, 116 gave a wrong goal list from text
alone, and 84 still did with a perfect goal picture. Several put a part in a wrong seat or turn a decoy into a goal.

Method [ran]: the real `task_parse.py`, `normalise.py`, `merge_goal_view` and `dedupe_seats` were imported with the
robot and cv2 stubbed, no simulator (`harness.py`). The harness reproduces 145 of 145 parse lines logged in sub-09
and sub-10 runs. "G" means the true filled seats were supplied as the goal-view result. The wordings are the
reviewer's own, so the counts are not judged-run rates. Everything after the goal list (twin, engine score) is
[inference]. Daniel's main session re-ran 7 of the cases with the same result.

Run: `RC_SUBMIT=<checkout of the submit branch> python run_cases.py` (also `run_cases2.py`, `run_cases3.py`);
outputs `out.json`, `out2.json`, `out3.json`. Paths below are in `rcpolicy/` on `submit` (sub-12, 8f1349a);
E = `reality-check-contestant-pack/reality-check-practice/engine/rc_engine/tasks`.

## 1. Map: instruction to goals [read]
1. `agent.py:586-587` twin_script calls `_init_world` (`:200-204`), which runs `Perceiver.initial`
   (`perception.py:589`); the text is parsed at `:591`.
2. `task_parse.py:81-101` parse: negated parts are cut out (`:43-49, 68-78`), then `_parse`, then "not the largest"
   (`:92-100`).
3. `_parse` (`:104-137`) runs the keyword parser `parse_kw` (`:140-264`) and `normalise.rule_parse`
   (`normalise.py:159-271`, LLM off at `:109`). It keeps normalise's result unless the keyword parser has more goals
   or a through / standing goal (`:135-137`). Left / right selectors are dropped (`:120-125`).
4. `resolve` (`task_parse.py:276-338`) maps each mention to a table part: size word, M-size, nearest / farthest
   tray, robot or fixture (`:327-331`), else the highest-confidence blob (`:335`). "Both / all" takes every part of
   the kind (`:314-319`). If no part of that kind is left, another part is retyped (`:302-313`).
5. `_goal_for` (`:341-359`) picks the seat: tray, tray:standing, own hole or pocket (`geometry.py:37-39`), washer
   hole (default bore_m30 plus "?"), "on", bore+washer. A seat named by size overrides it (`:384-398`, called at
   `perception.py:718`).
6. The ordered flag comes from words only: `perception.py:717`, fed by `normalise.py:150-151, 257` (reversal
   `:258-268`) and `task_parse.py:28, 240`.
7. `merge_goal_view` (`perception.py:782-866`) segments the wrist goal image. `goal_view_seats` (`:430-464`) fits
   the fixture (needs IoU 0.85, `:441`), then tests holes and pockets (`:351-371`), the washer ring (`:462`) and a
   tray pixel count (`:448-459`).
8. Merge rules: a text hole or pocket that is not filled moves to the single other filled seat of that kind, and
   the part is switched or retyped (`:804-823`). Unclaimed filled seats get a part (`:827-850`). The tray is used
   only if the text gave nothing and one target part is left (`:851-857`). Washers go first (`:863-865`).
9. `dedupe_seats` (`:490-524`, called at `:720`) spreads two goals that share one seat. The goal list is then
   frozen for the episode (`:721-723`) and later surveys rebuild from it (`:724-774`).
10. A close look may retype and re-target (`agent.py:628-636`). `_twin_plan_raw` (`:310-413`) builds the twin
    (`twin.py:60-185`, goal forms `:81-112`, impossible fits rejected `:129-135`) and runs Track B's expert: text
    order if ordered, else holes, pockets, tray, stacks (`bexpert/experts.py:1045-1067`).

## 2. Failure cases: all 116 [ran]
Notation: b16 / b24 / b30 bolts, n24 / n30 / n36 nuts, w washer, H16 / H24 / H30 holes, P24 / P30 / P36 pockets.
T = text alone, G = with a correct goal picture. One output shown means T and G are the same. From text alone: 22
no goal, 28 wrong seat, 21 wrong part, 15 extra goal, 15 missing goal, 8 wrong order, 7 order flag missed. The goal
picture rescued 32 and broke none.

**A. Wrong seat, picture does not help (8).** `fixture` is a hole word [read `normalise.py:139`], and a tray in the
picture never overrides a text hole [read `perception.py:804-806`].
- "Put the bolt in the fixture tray." / "Move the bolt to the fixture tray." / "Put the bolt leaning against the
  fixture into the tray." / "Put the bolt beside the fixture into the tray." / "Take the bolt from in front of the
  fixture and put it in the tray." -> b30>H30
- "Place the washer in the fixture's tray." -> w>H30
- "Don't put the bolt in the tray; put it in its hole." / "Put the bolt not in the tray but in its hole." -> b30>tray

**B. "Tray" in a position phrase read as the destination (7)** [read `normalise.py:147, 219-222`]. Table: b30 near
the robot, b16 near the tray; want b16>H16.
- "Insert the bolt near the tray into its hole." / "The bolt close to the tray goes into its hole." / "Insert the
  bolt beside the tray into its hole." / "Insert the bolt by the tray into its hole." / "Insert the bolt on the
  tray side into its hole." -> T b30>tray; G b30>tray + b16>H16
- "Seat the nut near the tray in its hex pocket." (n24, n36; want n36>P36) -> T n36>tray; G n36>tray + n24>P36
- "Of the two bolts, insert the one nearer the tray into its hole." -> b30>tray + b16>tray

**C. Selector not understood, biggest blob taken (15)** [read `task_parse.py:335`]. G is right unless noted.
- Want b24, got b30>H30: "Insert the bolt nearest to you into its hole." / "Insert the nearest bolt into its hole." /
  "Insert the bolt near the robot into its hole." / "Insert the bolt closest to the base into its hole." / "Insert
  the right-hand bolt into its hole." / "Insert the 70 mm long bolt into its hole." / "Insert the bolt with the
  thinner shank into its hole." / "Insert the lesser bolt into its hole." / "Insert the second-largest bolt into
  its hole."
- Want b16: "Insert the bolt on the left into its hole." -> b30>H30; "Insert the 50 mm bolt into its hole." /
  "Insert the bolt with the smaller head into its hole." -> b24>H24
- "Seat the nut of the smaller size in its pocket." -> n36>P36
- "Insert the bolt that is smaller into its hole." (public bolt + nut table) -> b24>H16, T and G. A size word within
  three tokens of "hole" is read as the hole's size [read `task_parse.py:213-223`].
- "Seat the nut that is neither the largest nor the smallest in its pocket." -> T n36>P24; G n36>P30

**D. "Two" read as both, decoy listed first (3)** [read `task_parse.py:314-319`].
- "Of the two bolts, put the smaller one in its hole." / "There are two bolts; insert the shorter into its hole."
  (public bolt + nut table) -> b24>H24 + b16>H16
- "Seat the smaller one of the two nuts in its pocket." -> n36>P36 + n24>P24

**E. Part word used as a seat name invents a second goal (9)** [read `normalise.py:246-254`,
`task_parse.py:302-313`]. Table b24 + n36 unless noted.
- "Insert the bolt into the bolt hole." -> b24>H24 + n36>H30 (nut retyped b30)
- "Put the bolt in its bolt hole and the nut in its nut pocket." -> b24>H24 + n36>H30 (nut retyped b30, no pocket goal)
- "Seat the nut in the nut pocket." / "Seat the nut in the M36 nut pocket." -> n36>P36 + b24>P30 (bolt retyped n30)
- "Insert the smaller bolt into the M16 bolt hole." (public bolt + nut table) -> b16>H16 + b24>H24 (decoy)
- "Place the washer over the bolt hole." (b16, w) -> w>on-bolt + b16>H16
- "Put the washer over the M24 bolt hole." / "Lay the washer flat over the smaller bolt's hole." (b24, b30, w)
  -> w>on-bolt + b24>H24
- "Cover the M16 bolt's hole with the washer." -> b16>H16

**F. Bolt through washer (13).** Table b24, b30, w; want w>H30 + b30>H30+w unless noted.
- "Put the washer over the M30 hole and then put the M30 bolt in that hole." / "Put the washer on the largest hole
  and seat the largest bolt in that hole on top of it." / "Put the washer over the hole that matches the bolt, then
  insert the bolt into the hole." / "Insert the bolt into its hole with the washer between its head and the
  fixture." -> w>H16 + b30>H30, washer retyped b16. `dedupe_seats` treats washer plus bolt on one hole as a clash
  [read `perception.py:497-522`].
- "Place the washer over the M30 hole, then drop the M30 bolt through the washer into the hole." / "Lay the washer
  flat over the larger bolt's hole, then insert the larger bolt through the washer into its hole." -> w>H16
  (retyped b16) + b24>H24 (other bolt) + b30>H30+w
- "Put the washer over the hole that matches the M24 bolt, then put the M24 bolt in that hole." -> w>H16 (retyped
  b16) + b24>H24 + b30>H30 (other bolt)
- "Insert the larger bolt into its hole through the washer." / "Insert the M30 bolt into its hole on top of the
  washer." -> b30>H30 only
- "Seat the M24 bolt in its hole with the washer under its head." -> b24>H24 only
- "Insert the larger bolt through the washer." -> b30>H30+w only; the twin then invents a washer already on the hole
  [read `twin.py:93-101`]
- "Lay the washer over the hole for the larger bolt, then insert that bolt." / "Set the washer over the largest
  hole, then stand the largest bolt in it." -> w>H30 only

**G. Washer (11).**
- No goal, T and G: "Cap the bolt with the washer." / "Fit the washer to the bolt." / "Leave the washer on the
  bolt." / "Put the washer on the head of the standing bolt." / "Ring the standing bolt with the washer."
- "Put the washer over the middle hole." -> w>H24 even when the picture shows H16. "Middle" is read as size; the
  middle hole of the row is H16 [read `fixture_v3.json` bores].
- T w>H30 (default), G right: "Lay the washer over the hole." / "Lay the washer flat over the hole that matches the
  smaller bolt." / "Lay the washer flat over the hole of the smaller bolt." / "Lay the washer flat over the hole
  that the smaller bolt fits."
- "Put the large nut in the middle pocket." -> T n36>P30; G right

**H. "Leave" read as "do not touch" (8)** [read `task_parse.py:45`].
- T no goal, G right when one target-size part is on the table: "Leave the bolt in the tray." / "Leave the washer
  in the tray." / "Leave the nut in its hex pocket." (two tables)
- "Leave the bolt in the tray." with a clutter M24 nut on the table -> no goal, T and G
- "Leave the bolt standing on its head in the tray." -> T no goal; G b30>tray, not standing
- "Seat the nut in the pocket that matches its size and leave the bolt in the tray." -> n36>P36 only
- "Leave the nut in the tray and the bolt in its hole." -> b24>H24 only

**I. No goal from text (11).** G right unless noted.
- "Place the fastener in the container." / "Move the part into the tray." / "Into the tray goes the bolt." / "Drop
  the spacer into the tray." / "Fill the M16 hole with the matching bolt." / "The hex pocket should receive the
  nut." / "Insert the bolt." / "Return each part to its seat." / "Put the M30 parts in their seats."
- "Move every part except the washer into the tray." (b16, w) -> no goal, T and G
- "Seat the nut, then insert the bolt." -> T no goal; G b24>H24 + n36>P36, unordered, bolt first

**J. Counts (8).**
- "Put the bolts in the tray." -> b30>tray only; "Put the nuts in the tray." -> n36>tray only
- "Place the nuts in their hex pockets." -> T n36>P36 only; G right
- "Put the washer in the tray, then the bolt." -> w>tray only; "Put the bolt in the tray, then the washer." ->
  b16>tray only
- "Seat the nut in the hex pocket that matches its size, then insert the bolt." -> T n36>P36 only; "Insert the bolt,
  then seat the nut." -> T b24>H24 only. G adds the other part but the order flag is lost.
- "Put everything in the tray." with a clutter M24 nut on the table -> b30>tray + n24>tray

**K. Standing in the tray (8)** [read `task_parse.py:237`].
- Got b30>tray, lying: "Put the bolt in the tray, head down." / "Set the bolt in the tray so that it stands on its
  head." / "Put the bolt vertically in the tray, resting on its head." / "Set the bolt on end in the tray." / "Put
  the bolt in the tray with its head down and its shank pointing up." / "Put the bolt upside down in the tray." /
  "Put the bolt in the tray so that it stands head down."
- "Put the standing bolt in the tray." -> b30>tray-standing, not asked for

**L. Order (15).** Table b24, n36.
- Flag missed (ordered=False): "Insert the bolt into its hole and seat the nut in its pocket, in that order." /
  "Insert the bolt into its hole; when that is done, seat the nut in its pocket." / "Start with the nut in its
  pocket and finish with the bolt in its hole." / "With the bolt already in its hole, seat the nut in its pocket." /
  "Insert the bolt into its hole and subsequently seat the nut in its pocket." / "Insert the bolt into its hole.
  Following that, seat the nut in its pocket." / "1. Insert the bolt into its hole. 2. Seat the nut in its pocket."
- Nut first, bolt wanted first, ordered=True: "Seat the nut in its pocket, having first inserted the bolt into its
  hole." / "The nut goes in its pocket second; the bolt goes in its hole first." / "The nut goes in its pocket, but
  first insert the bolt into its hole."
- Nut first, bolt wanted first, ordered=False: "Prior to seating the nut in its pocket, insert the bolt into its
  hole." / "Seat the nut in its pocket, but not until the bolt is in its hole." / "Seat the nut in its pocket;
  beforehand, insert the bolt into its hole."
- "Move the washer and the bolt to the tray, bolt first." -> w>tray, b16>tray, ordered=True
- "Put the nut in the tray, then lay the washer over the largest hole." -> w>H30, n36>tray, ordered=True. The
  washer is forced first [read `perception.py:863-865`].

Context: the team's own phrasing set on sub-12 gives mild 71/74 and hard 29/74 (26 of the 45 hard misses give no
goal) [ran]. On sub-09 the hard arm lost 18 of 144 episodes, mean -11.15 points [read
`tracks/D_eval/phrasing_test/compare_sub-09.json`]. PR #5 (Daniel's phrasing session) adds rule patterns for that
set; it was not part of this probe.

## 3. Goal-image reading
- **Text and picture disagree.**
  - Hole against hole (or pocket against pocket) with exactly one candidate: the picture wins, and the part is
    switched to the table part of that seat's size, else retyped [read `perception.py:804-823`] [ran: "Insert the
    larger bolt into its hole." with picture H24 -> b24>H24].
  - Text hole, picture tray only: the text is kept [ran: group A]. Silent wrong seat.
  - Text tray, picture hole: the text is kept and a second goal is added [ran: group B, n24>P36]. Silent wrong part
    in a goal seat.
  - Washer hole named in text: the text wins [ran: "middle hole"].
- **Seat the text did not name.** A goal is added: the part of that seat's size, else the nearest size of that
  shape [read `:827-850`]. A false seat reading would insert a decoy [ran: public table plus a false H24 adds
  b24>H24]. In the logs there was no false hole or pocket in 144 goal pictures (sub-09 dev) and one missed pocket in
  sub-10 [ran: logs].
- **Fit fails (IoU below 0.85).** Empty set, one log line, no retry in the episode [read `:441-442, 714-723`]. Text
  goals stand. A washer with no named hole goes to H30 [read `task_parse.py:350-352`]. Ambiguous text takes the
  biggest blob. No text goals means the robot re-surveys until time out, 0 points [read `agent.py:612-627`].
- **Tray goal.** One boolean: more than 40 part pixels inside the tray outline [read `:448-459`]. It cannot say
  which part, how many, or standing. It is used only when the text gave nothing and exactly one target-size part is
  left [read `:851-857`].
  - It is also unreliable: 26 of 144 logged pictures read "tray" with nothing in it, always with a bolt in H24 / H30
    or the washer over H30 [ran: logs]. (Main session, sub-12 stratified runs: 65 of 288 episodes without a tray
    goal read "tray" as filled.)
  - Real case: an unparsed text plus a false tray moved a leftover nut to the tray (sub-09 hard, g_b24_hole).
  - The information is in the picture: the engine draws every tray part in its own slot, lying or standing [read
    `E/tabletop.py:1419-1426`], and leaves non-goal parts where they started [read `E/tabletop.py:2111-2113`].
- **Size mismatch.** For holes and pockets the filled seat wins as above; one bolt seen as M24 with picture H30 is
  retyped M30 [ran]. For the tray there is no check.
- **Silent wrong goals:** groups A, B, D, E, F.

## 4. Position words
- **Engine definition** [read `E/variation.py:49, 362-376, 411-415`, `E/tabletop.py:1751, 1886-1894`]: the only
  condition is `nearest:<part>:tray|robot`. The part must be nearest by at least 3 cm among same-shape parts,
  clutter included. The reference is the tray inner centre or the world origin, in base-frame xy.
- **Ours:** same reference points and frame [read `task_parse.py:327-331`, `geometry.py:91`]; nearest or farthest
  among target-size parts of that kind, no margin. Consistent with the engine [inference]. "Fixture" uses the
  footprint centre, which has no engine equivalent.
- **Understood** [ran]: nearer, nearest, closer, closest, next to, farther, further, farthest, furthest, with tray,
  bin, fixture, block, robot, arm.
- **Not understood** [ran]: near, close to, by, beside, "on the tray side", "to you", "the base", a bare "the
  nearest bolt", left and right (parsed, then dropped at `task_parse.py:120-125`). The result is the biggest blob,
  or the tray as destination.

## 5. Ordered tasks
- The flag is set from words only [read `perception.py:717`]. In the engine, order is a task field that is
  independent of the wording [read `E/tabletop.py:383, 509-511`]; the public bolt + nut task says "then" and is
  unordered [read its JSON notes].
- With no cue word we run holes, pockets, tray, stacks, not the instruction order. `expert_generic` has a
  `goal_order` hook, but `twin.py:247-250` does not pass it [read `bexpert/experts.py:1045-1067`].
- If such a task is ordered and its second placement lands first, the engine marks the order broken for good, and
  at most 15/n points remain [read `E/tabletop.py:1674-1687, 1696`]. The first-met latch fires on the geometric
  test alone, even while the part is still in the gripper [read `E/tabletop.py:2173-2175`].
- The washer-first sort also overrides a stated order [read `perception.py:863-865`].

## 6. Ranked fixes
One hidden task is 18.75 % of the total, so a wording that zeroes one costs about 15 total points. The free test
for every parser fix is this probe set (under 5 s, no simulator) plus `tracks/D_eval/phrasing_test/parse_check.py`;
public lines and logged wordings must not change.

| # | Fix | Expected impact | Risk | Effort | Cheapest test |
|---|---|---|---|---|---|
| 1 | `fixture` is a seat word only when no tray / hole / pocket word follows (`normalise.py:139, 223`); "leave / keep X in / on a seat" is a placement (`task_parse.py:45`) | [ran, runtime patch `whatif.py`] 6 + 8 probes fixed, 0 of 202 logged or public wordings worse | very low | 0.5 h | free probe |
| 2 | Stop inventing goals: no retype when a part of that kind exists (`task_parse.py:302-313`); "bolt hole", "bolt's hole", "nut pocket" are seat names (`normalise.py:246-254`); washer plus bolt on one hole is a stack, never spread or retyped (`perception.py:490-524`), with the picture arbitrating | groups E and F, 22 probes, all the decoy-insert and washer-as-bolt cases [inference] | low | 1.5 h | free probe, then sim on hd_b30_thru_w33 with the group F wordings |
| 3 | Tray as position: near, by, beside, close to, "on the tray side" followed by another seat word means nearest tray. In `merge_goal_view`: picture shows only the tray, so a text hole goal becomes tray; fit OK and no tray, so drop a text tray goal. Trust "tray" only when no hole, pocket or washer seat is filled | group B and a backstop for A [inference] | low | 1 h | free probe plus one phrasing arm on bolt_to_tray |
| 4 | Order: pass the goal list order as `goal_order`; add the unused `ORDER_CUES` words to `_ORDER` (`normalise.py:82-84, 150`); reversal for "prior to", "beforehand", "not until", "but first", "having first", "X second, Y first", "bolt first"; washer first only under a bolt | [ran, runtime patch] cue words alone fix 6 probes with 0 logged changes; all of group L [inference] | medium: the public bolt + nut task runs nut first on 2 of 9 pool lines | 1 h plus a gate run | A/B on the public task |
| 5 | Keep seatless mentions as hints: filled seats and the tray go to hinted parts first; if nothing on the fixture is filled and a washer and a standing bolt are on the table, the goal is washer on bolt | groups I, H and the five no-goal washer lines, plus the hard arm [inference] | low to medium | 1.5 h | parse_check.py, then the phr-hard sim arm |
| 6 | Counts: bare plural means all of that kind; "of the two X, the smaller one / the one nearer" means one part; "then the bolt" inherits the previous seat | groups D and J [inference] | low | 1 h | free probe |
| 7 | Standing words: head down, on end, upside down, stands, vertical, "on its head" with a tray seat; ignore "standing" directly before the part word (`task_parse.py:237`) | group K [inference] | low | 0.25 h | free probe |
| 8 | Size words: seat size only from the word directly before hole / pocket (`task_parse.py:213-229`); add 50 / 70 / 100 mm, near, close to, by, base; an unknown selector lets the picture choose, never the biggest blob (`:335`) | group C; 13 of 15 already rescued when the picture works [ran] | low | 1 h | free probe |
| 9 | Tray reader: per blob in the tray outline give class, count, lying or standing; remove the false tray | tray goals without text, and makes fix 3 complete [inference] | medium | 2 to 3 h | goal-picture renders on GPU |
| 10 | Stack reader: when a hole mouth is covered, also test a ring outside the bolt head for the washer rim | bolt through washer without text (six group F lines) [inference] | medium | 2 h | M24 and M30 goal renders to set the ring |

[DECISION] Fix 4 changes the execution order on the public bolt + nut task for two pool lines; gate it before it
ships.
