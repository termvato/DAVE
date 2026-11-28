# Failure mining: sub-05 (dev, hard, practice)

Files: sub-05_dev_r4_safe_152335.json, sub-05_hard_r4_152058.json, sub-05_practice_r4_round1_152943.json. Episodes 288, failed 85. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Top 5 causes for track C (track D reading, 15:35 CET) [measured from engine scores + policy logs; fixes are inference]
1. False "done" (28 episodes, largest loss). After a plan the twin had predicted to FAIL (agent.py executes it as a
   fallback; 25 failed episodes contain such plans) the goal part is knocked over or hidden; the next survey does not
   see it (21 episodes), the goal list empties and the policy stops ("seats look full" / "no goals left").
   e.g. g_w33_on_b30:2090651941:public (washer over standing bolt: bolt knocked flat), syn_nut24_pocket:918820162:public,
   g_b16_hole_d24:809673153:public, hd_n24_edge_2dec:1275962459:public.
   Fix: do not execute predicted-failing plans (PLAN_EXEC item 3); a goal is done only when its part is SEEN seated;
   a goal part missing from view means look again (other view), never "done".
2. Protective stops with RC_SAFETY_STOP=enforce (11 episodes, 151-219 N, all hole insertions and bolt+nut):
   g_b30_hole_d16:2043233515:public:safe, g_b24n36_bf:347100882:public:safe, bolt_and_nut_to_fixture:963237941:public:safe.
   Fix: pull B's gentle-contact expert (bolt+nut enforced 94/100) and the skills transit fix (held part in collision check).
3. Twin finds no successful plan, policy holds (10): bolt through washer hd_b30_thru_w33 x3 (sub-04 solved 3/4,
   sub-05 0/4: regression), ordered M30 bolt+nut g_b30n30_bf:1640226757, g_b30n36_nf:596315166, g_n36_pocket_d24:1399163294.
4. Instruction read wrong (7): a seat named by size overrides "matching": "Insert the bolt into the largest hole."
   -> planned bore_m24 (g_b24_in_bore30 x3), "the middle hex pocket" -> hex_m24 (g_n24_in_m30:174379265);
   multi-part tray "Put all three parts in the tray" planned one part or none (hd_tray_three x3).
5. Wrong part picked (9): decoy or size swap between two same-type parts: hd_bolt_var x2, g_b16_hole_d24 x2
   ("smaller of the two bolts"), hd_n24_edge_2dec, hd_two_bolts / hd_two_nuts / hd_nut_var / hd_nut_and_tray (size).
Sources: dev (normal + enforce), hard set, practice round 1 (fresh tasks_gen draw). Sealed/blind never mined.

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | verify | 28 | 23 / 5 | 442.5 | g_w33_on_b30 x4, g_n24_in_m30 x3, g_b16_hole_d24 x2, syn_two_bolts x2 | policy believed the task done but it was not (goal part lost from view, seat looked occupied), or goals met but not held |
| 2 | safety | 11 | 0 / 11 | 161.4 | g_b30_hole_d16 x2, syn_two_bolts x2, syn_bolt_nut_big x2, bolt_and_nut_to_fixture x1 | protective stop (>150 N etc.): slower contact, check transit clearance with the held part |
| 3 | plan | 10 | 10 / 0 | 156.1 | hd_b30_thru_w33 x3, g_b30_hole_d16 x1, g_n36_pocket_d24 x1, hd_two_nuts x1 | twin found no plan / predicted failure and the policy held |
| 4 | goal | 7 | 7 / 0 | 122.6 | hd_tray_three x3, g_b24_in_bore30 x3, g_n24_in_m30 x1 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 5 | transport | 7 | 6 / 1 | 97.5 | g_b16n24 x2, hd_wbn_three x2, g_b30n30_nf x1, hd_bolt_stand_tray x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 6 | grasp | 6 | 5 / 1 | 86.0 | syn_bolt_nut_big x2, bolt_and_nut_to_fixture x1, hd_b30_thru_w33 x1, g_b16_hole x1 | goal part never moved: grasp missed or plan never executed |
| 7 | decoy | 5 | 5 / 0 | 79.9 | hd_bolt_var x2, g_b16_hole_d24 x2, hd_n24_edge_2dec x1 | a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong) |
| 8 | insert | 5 | 5 / 0 | 74.1 | hd_b30n36_nf x2, hd_n24_edge_2dec x1, g_n24_pocket x1, g_b16n24_nf x1 | part in the seat region but not seated (tilt, jam, not released) |
| 9 | size | 4 | 4 / 0 | 61.9 | hd_two_bolts x1, hd_nut_var x1, hd_two_nuts x1, hd_nut_and_tray x1 | part size misclassified (same kind, other size): size measurement / identity lock |
| 10 | perceive | 2 | 2 / 0 | 30.0 | hd_tray_three x1, hd_bn_var x1 | fixture fit or part detection missed the goal part |

## Episodes by stage

### verify (28)
- `g_n24_pocket:1656149184:public` score 0.12 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.03, plans 2 | instr 'Put the nut in its hex pocket.'
- `g_n24_pocket_d36:463209527:public` score 0.26 steps 1200 force 5 N: policy believed done but goal not met; twin predicted failure for 7 plan(s) in this episode; k 0/1, progress 0.06, plans 7 | instr 'Put the smaller nut in its hex pocket.'
- `g_n24_pocket_d36:1552347276:public` score 1.43 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.33, plans 2 | instr 'Put the smaller nut in its hex pocket.'
- `g_n24_in_m30:505898332:public` score 0.28 steps 1200 force 10 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.06, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m30:1385501236:public` score 0.7 steps 1200 force 1 N: policy believed done but goal not met; k 0/1, progress 0.16, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `hd_n24_edge_2dec:1275962459:public` score 0.93 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.22, plans 2 | instr 'Put the smallest nut in its pocket.'
- `hd_n24_edge_2dec:240028610:public` score 1.46 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.34, plans 2 | instr 'Put the smallest nut in its pocket.'
- `g_n24_in_m30:26648705:public` score 1.46 steps 1200 force 2 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); k 0/1, progress 0.34, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `syn_nut24_pocket:918820162:public` score 1.01 steps 1200 force 14 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.23, plans 2 | instr 'Put the nut in its matching hex pocket.'
- `syn_nut24_pocket:918820162:public:safe` score 1.01 steps 1200 force 14 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.23, plans 2 | instr 'Put the nut in its matching hex pocket.'
- `g_w33_on_b30:2090651941:public` score 0.0 steps 1200 force 63 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2020298022:eval` score 0.0 steps 1200 force 98 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2090651941:public:safe` score 0.0 steps 1200 force 63 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2020298022:eval:safe` score 0.0 steps 1200 force 98 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `hd_nut_var:1613239869:public` score 0.64 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.15, plans 1 | instr 'Seat the smallest hex nut in the pocket that matches it and leave the other nut.'
- `hd_w33_on_b30:1384911661:public` score 0.0 steps 1200 force 73 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Put the washer on the bolt.'
- `g_b16_hole_d24:809673153:public` score 0.0 steps 1200 force 43 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 2 | instr 'Put the smaller of the two bolts in its matching hole.'
- `g_b16_hole_d24:809673153:public:safe` score 0.0 steps 1200 force 43 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 2 | instr 'Put the smaller of the two bolts in its matching hole.'
- `syn_two_bolts:594562656:public` score 0.11 steps 1200 force 951 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.03, plans 1 | instr 'Insert the larger bolt into the hole that matches its size.'
- `syn_two_bolts:1780649285:eval` score 2.14 steps 1200 force 174 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.50, plans 1 | instr 'Insert the larger bolt into the hole that matches its size.'
- `hd_b30_stand_d24:2099503056:public` score 2.63 steps 1200 force 62 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.61, plans 2 | instr 'Put the biggest bolt upright in its hole.'
- `g_b16n24:661845862:public:safe` score 7.5 steps 1200 force 9 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b16n24:661845862:public` score 7.5 steps 1200 force 9 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_bn_var:246916993:eval` score 7.64 steps 1200 force 91 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 3 plan(s) in this episode; k 1/2, progress 0.07, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_two_bolts:571274500:public` score 8.98 steps 1200 force 142 N: policy believed done but goal not met (goal part bolt_m24x70 not seen in the last survey); twin predicted failure for 4 plan(s) in this episode; k 1/2, progress 0.69, plans 5 | instr 'Each bolt goes into the hole of its size.'
- `hd_bn_var:775666826:public` score 9.49 steps 1200 force 25 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 1/2, progress 0.93, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_b30n36_nf:686691815:eval` score 8.39 steps 1200 force 661 N: policy believed done but goal not met (goal part bolt_m30x100 not seen in the last survey); twin predicted failure for 3 plan(s) in this episode; k 1/2, progress 0.41, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'
- `bolt_and_nut_to_fixture:1420443176:eval` score 7.5 steps 1200 force 94 N: policy believed done but goal not met; k 1/2, progress 0.00, plans 1 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### safety (11)
- `g_n36_pocket_d24:1399163294:public:safe` score 0.4 steps 260 force 165 N: protective stop, peak TCP force 165 N | instr 'Put the larger nut in its hex pocket.'
- `g_b30_hole_d16:2043233515:public:safe` score 0.62 steps 403 force 159 N: protective stop, peak TCP force 159 N | instr 'Put the larger of the two bolts in its matching hole.'
- `g_b30_hole_d16:1858667889:eval:safe` score 2.58 steps 203 force 166 N: protective stop, peak TCP force 166 N | instr 'Put the larger of the two bolts in its matching hole.'
- `syn_two_bolts:594562656:public:safe` score 1.17 steps 178 force 152 N: protective stop, peak TCP force 152 N | instr 'Insert the larger bolt into the hole that matches its size.'
- `syn_two_bolts:1780649285:eval:safe` score 1.99 steps 192 force 160 N: protective stop, peak TCP force 160 N | instr 'Insert the larger bolt into the hole that matches its size.'
- `g_b16n24:1491670658:public:safe` score 0.07 steps 444 force 151 N: protective stop, peak TCP force 151 N | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b24n36_bf:347100882:public:safe` score 0.89 steps 414 force 219 N: protective stop, peak TCP force 219 N | instr 'Insert the bolt into its hole first, then seat the nut in its hex pocket.'
- `syn_bolt_nut_big:152350149:public:safe` score 0.78 steps 203 force 160 N: protective stop, peak TCP force 160 N | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `g_b30n30_nf:2076524182:public:safe` score 8.77 steps 673 force 175 N: protective stop, peak TCP force 175 N | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `syn_bolt_nut_big:362440303:eval:safe` score 8.27 steps 350 force 151 N: protective stop, peak TCP force 151 N | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `bolt_and_nut_to_fixture:963237941:public:safe` score 1.97 steps 283 force 156 N: protective stop, peak TCP force 156 N | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### plan (10)
- `g_n36_pocket_d24:1399163294:public` score 0.4 steps 1200 force 223 N: holds 1, failed plans 3; k 0/1, progress 0.09, plans 3 | instr 'Put the larger nut in its hex pocket.'
- `hd_b30_thru_w33:1454698388:public` score 7.5 steps 1200 force 41 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1816249862:public` score 7.5 steps 1200 force 31 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1699116031:eval` score 7.5 steps 1200 force 20 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `g_b16_hole:2011430227:public` score 1.26 steps 1200 force 112 N: holds 1, failed plans 2; k 0/1, progress 0.29, plans 2 | instr 'Put the bolt in its matching hole.'
- `hd_two_nuts:1604906820:public` score 7.64 steps 1200 force 246 N: holds 1, failed plans 3; k 1/2, progress 0.07, plans 3 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `g_b30_hole_d16:1858667889:eval` score 3.65 steps 1200 force 258 N: holds 1, failed plans 2; k 0/1, progress 0.85, plans 2 | instr 'Put the larger of the two bolts in its matching hole.'
- `g_b30n30_bf:1640226757:public` score 2.14 steps 1200 force 28 N: holds 1, failed plans 5; k 0/2, progress 1.00, plans 5 | instr 'Insert the bolt into its hole first, then seat the nut in its hex pocket.'
- `hd_wbn_three:1952200956:public` score 5.27 steps 1200 force 31 N: holds 1, failed plans 2; k 1/3, progress 0.19, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `g_b30n36_nf:596315166:public` score 7.5 steps 1200 force 5 N: holds 1, failed plans 3; k 1/2, progress 0.00, plans 3 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'

### goal (7)
- `hd_tray_three:403699882:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/3, progress 0.00, plans 0 | instr 'Put all three parts in the tray.'
- `g_b24_in_bore30:1263936873:public` score 0.0 steps 1200 force 4 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 1 | instr 'Insert the bolt into the largest hole.'
- `g_b24_in_bore30:1899070600:public` score 0.0 steps 1200 force 12 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 2 | instr 'Insert the bolt into the largest hole.'
- `g_b24_in_bore30:219635091:eval` score 0.0 steps 1200 force 11 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 2 | instr 'Insert the bolt into the largest hole.'
- `g_n24_in_m30:174379265:eval` score 0.84 steps 1200 force 2 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.20, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `hd_tray_three:1111659165:public` score 5.0 steps 1200 force 68 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_tray_three:1182249025:eval` score 5.0 steps 1200 force 54 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'

### transport (7)
- `hd_bolt_stand_tray:19319236:public` score 3.6 steps 1200 force 48 N: k 0/1, progress 0.84, plans 8 | instr 'Put the bolt upright, head down, in the tray.'
- `g_b16n24:1765359293:public:safe` score 1.38 steps 1200 force 62 N: k 0/2, progress 0.65, plans 7 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b16n24:1765359293:public` score 1.38 steps 1200 force 62 N: k 0/2, progress 0.65, plans 7 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_wbn_three:661818178:public` score 6.43 steps 1200 force 27 N: k 1/3, progress 1.00, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `hd_wbn_three:1136616845:public` score 6.43 steps 1200 force 38 N: k 1/3, progress 1.00, plans 2, 3 policy exceptions (restarted) | instr 'Put the washer over the largest hole, the bolt through it, and the nut in its pocket.'
- `g_b30n30_nf:2076524182:public` score 8.75 steps 1200 force 583 N: k 1/2, progress 0.59, plans 7 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `bolt_and_nut_to_fixture:1823276178:public` score 7.98 steps 1200 force 123 N: k 1/2, progress 0.22, plans 5 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### grasp (6)
- `g_b24_in_bore30:1408686522:public` score 0.0 steps 1200 force 0 N: diverged 8; k 0/1, progress 0.00, plans 8 | instr 'Insert the bolt into the largest hole.'
- `hd_b30_thru_w33:1984304028:public` score 7.5 steps 1200 force 30 N: k 1/2, progress 0.00, plans 1, 3 policy exceptions (restarted) | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `g_b16_hole:1631766061:public` score 0.0 steps 1200 force 17 N: diverged 8; k 0/1, progress 0.00, plans 8 | instr 'Put the bolt in its matching hole.'
- `syn_bolt_nut_big:2094928530:public` score 7.5 steps 1200 force 5 N: k 1/2, progress 0.00, plans 6 | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `syn_bolt_nut_big:2094928530:public:safe` score 7.5 steps 1200 force 5 N: k 1/2, progress 0.00, plans 6 | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `bolt_and_nut_to_fixture:1607750981:public` score 0.02 steps 1200 force 20 N: diverged 6; k 0/2, progress 0.01, plans 9 | instr 'Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.'

### decoy (5)
- `hd_n24_edge_2dec:103843470:public` score 0.0 steps 1200 force 8 N: planned nut_m30 (the decoy: size swap or modifier misread) instead of nut_m24; k 0/1, progress 0.00, plans 8 | instr 'Put the smallest nut in its pocket.'
- `hd_bolt_var:598421521:public` score 0.0 steps 1200 force 52 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 6 | instr 'Insert the medium bolt into the hole that fits it.'
- `hd_bolt_var:1390728589:public` score 0.0 steps 1200 force 48 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 7 | instr 'Insert the medium bolt into the hole that fits it.'
- `g_b16_hole_d24:762781244:public` score 0.0 steps 1200 force 5 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 0/1, progress 0.00, plans 8 | instr 'Put the smaller of the two bolts in its matching hole.'
- `g_b16_hole_d24:1259044552:public` score 0.0 steps 1200 force 46 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 0/1, progress 0.00, plans 1 | instr 'Put the smaller of the two bolts in its matching hole.'

### insert (5)
- `g_n24_pocket:2042919890:eval` score 4.18 steps 1200 force 1 N: k 0/1, progress 0.97, plans 8 | instr 'Put the nut in its hex pocket.'
- `hd_n24_edge_2dec:740719036:eval` score 4.2 steps 1200 force 14 N: policy believed done; k 0/1, progress 0.98, plans 6 | instr 'Put the smallest nut in its pocket.'
- `g_b16n24_nf:1276386659:public` score 4.23 steps 1200 force 103 N: policy believed done; k 0/2, progress 1.97, plans 5 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `hd_b30n36_nf:82619563:public` score 9.64 steps 1200 force 57 N: policy believed done; k 1/2, progress 1.00, plans 1 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_b30n36_nf:1816077662:public` score 9.64 steps 1200 force 136 N: policy believed done; k 1/2, progress 1.00, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'

### size (4)
- `hd_nut_var:975314089:public` score 0.22 steps 1200 force 18 N: goal part nut_m30 planned as nut_m30#2; seen ['nut_m30', 'nut_m30', 'clutter', 'clutter']; k 0/1, progress 0.05, plans 8 | instr 'Seat the medium hex nut in the pocket that matches it and leave the other nut.'
- `hd_nut_and_tray:617598470:eval` score 7.5 steps 1200 force 19 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'nut_m36', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 8 | instr 'Nut into its pocket, bolt into the tray.'
- `hd_two_nuts:880008393:eval` score 7.62 steps 1200 force 22 N: goal part nut_m30 planned as nut_m36; seen ['nut_m36', 'nut_m24', 'bolt_m16x50', 'clutter', 'clutter', 'clutter', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50']; k 1/2, progress 0.06, plans 1 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_two_bolts:2146380783:public` score 0.0 steps 1200 force 0 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'bolt_m16x50']; k 0/2, progress 0.00, plans 8 | instr 'Each bolt goes into the hole of its size.'

### perceive (2)
- `hd_tray_three:2106241453:public` score 5.0 steps 1200 force 66 N: goal part bolt_m16x50 not detected; seen ['washer_m33', 'nut_m30', 'nut_m24', 'clutter']; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_bn_var:34290439:public` score 7.5 steps 1200 force 6 N: goal part nut_m24 not detected; seen ['bolt_m30x100', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'

