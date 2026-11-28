# Failure mining: sub-05 (hard)

Files: sub-05_hard_r4_152058.json. Episodes 72, failed 35. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | verify | 10 | 10 / 0 | 142.7 | hd_n24_edge_2dec x2, hd_bn_var x2, bolt_and_nut_to_fixture x1, hd_b30_stand_d24 x1 | all goals met at some point but not held at the end (displaced later, not at rest) |
| 2 | plan | 5 | 5 / 0 | 78.3 | hd_b30_thru_w33 x3, hd_two_nuts x1, hd_wbn_three x1 | twin found no plan / predicted failure and the policy held |
| 3 | size | 4 | 4 / 0 | 61.9 | hd_two_bolts x1, hd_nut_var x1, hd_two_nuts x1, hd_nut_and_tray x1 | part size misclassified (same kind, other size): size measurement / identity lock |
| 4 | goal | 3 | 3 / 0 | 51.6 | hd_tray_three x3 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 5 | decoy | 3 | 3 / 0 | 49.5 | hd_bolt_var x2, hd_n24_edge_2dec x1 | a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong) |
| 6 | transport | 3 | 3 / 0 | 45.7 | hd_wbn_three x2, hd_bolt_stand_tray x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 7 | insert | 3 | 3 / 0 | 41.2 | hd_b30n36_nf x2, hd_n24_edge_2dec x1 | part in the seat region but not seated (tilt, jam, not released) |
| 8 | perceive | 2 | 2 / 0 | 30.0 | hd_tray_three x1, hd_bn_var x1 | fixture fit or part detection missed the goal part |
| 9 | grasp | 2 | 2 / 0 | 27.0 | bolt_and_nut_to_fixture x1, hd_b30_thru_w33 x1 | goal part never moved: grasp missed or plan never executed |

## Episodes by stage

### verify (10)
- `hd_n24_edge_2dec:1275962459:public` score 0.93 steps 1200 force 1 N: policy believed done but goal not met; k 0/1, progress 0.22, plans 2 | instr 'Put the smallest nut in its pocket.'
- `hd_n24_edge_2dec:240028610:public` score 1.46 steps 1200 force 1 N: policy believed done but goal not met; k 0/1, progress 0.34, plans 2 | instr 'Put the smallest nut in its pocket.'
- `hd_nut_var:1613239869:public` score 0.64 steps 1200 force 1 N: policy believed done but goal not met; k 0/1, progress 0.15, plans 1 | instr 'Seat the smallest hex nut in the pocket that matches it and leave the other nut.'
- `hd_w33_on_b30:1384911661:public` score 0.0 steps 1200 force 73 N: policy believed done but goal not met; k 0/1, progress 0.00, plans 1 | instr 'Put the washer on the bolt.'
- `hd_b30_stand_d24:2099503056:public` score 2.63 steps 1200 force 62 N: policy believed done but goal not met; k 0/1, progress 0.61, plans 2 | instr 'Put the biggest bolt upright in its hole.'
- `hd_bn_var:246916993:eval` score 7.64 steps 1200 force 91 N: policy believed done but goal not met; k 1/2, progress 0.07, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_two_bolts:571274500:public` score 8.98 steps 1200 force 142 N: policy believed done but goal not met; k 1/2, progress 0.69, plans 5 | instr 'Each bolt goes into the hole of its size.'
- `hd_bn_var:775666826:public` score 9.49 steps 1200 force 25 N: policy believed done but goal not met; k 1/2, progress 0.93, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_b30n36_nf:686691815:eval` score 8.39 steps 1200 force 661 N: policy believed done but goal not met; k 1/2, progress 0.41, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'
- `bolt_and_nut_to_fixture:1420443176:eval` score 7.5 steps 1200 force 94 N: policy believed done but goal not met; k 1/2, progress 0.00, plans 1 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### plan (5)
- `hd_b30_thru_w33:1454698388:public` score 7.5 steps 1200 force 41 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1816249862:public` score 7.5 steps 1200 force 31 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1699116031:eval` score 7.5 steps 1200 force 20 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_two_nuts:1604906820:public` score 7.64 steps 1200 force 246 N: holds 1, failed plans 3; k 1/2, progress 0.07, plans 3 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_wbn_three:1952200956:public` score 5.27 steps 1200 force 31 N: holds 1, failed plans 2; k 1/3, progress 0.19, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'

### size (4)
- `hd_nut_var:975314089:public` score 0.22 steps 1200 force 18 N: goal part nut_m30 planned as nut_m30#2; seen ['nut_m30', 'nut_m30', 'clutter', 'clutter']; k 0/1, progress 0.05, plans 8 | instr 'Seat the medium hex nut in the pocket that matches it and leave the other nut.'
- `hd_nut_and_tray:617598470:eval` score 7.5 steps 1200 force 19 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'nut_m36', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 8 | instr 'Nut into its pocket, bolt into the tray.'
- `hd_two_nuts:880008393:eval` score 7.62 steps 1200 force 22 N: goal part nut_m30 planned as nut_m36; seen ['nut_m36', 'nut_m24', 'bolt_m16x50', 'clutter', 'clutter', 'clutter', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50']; k 1/2, progress 0.06, plans 1 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_two_bolts:2146380783:public` score 0.0 steps 1200 force 0 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'bolt_m16x50']; k 0/2, progress 0.00, plans 8 | instr 'Each bolt goes into the hole of its size.'

### goal (3)
- `hd_tray_three:403699882:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/3, progress 0.00, plans 0 | instr 'Put all three parts in the tray.'
- `hd_tray_three:1111659165:public` score 5.0 steps 1200 force 68 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_tray_three:1182249025:eval` score 5.0 steps 1200 force 54 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'

### decoy (3)
- `hd_n24_edge_2dec:103843470:public` score 0.0 steps 1200 force 8 N: planned nut_m30 (the decoy: size swap or modifier misread) instead of nut_m24; k 0/1, progress 0.00, plans 8 | instr 'Put the smallest nut in its pocket.'
- `hd_bolt_var:598421521:public` score 0.0 steps 1200 force 52 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 6 | instr 'Insert the medium bolt into the hole that fits it.'
- `hd_bolt_var:1390728589:public` score 0.0 steps 1200 force 48 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 7 | instr 'Insert the medium bolt into the hole that fits it.'

### transport (3)
- `hd_bolt_stand_tray:19319236:public` score 3.6 steps 1200 force 48 N: k 0/1, progress 0.84, plans 8 | instr 'Put the bolt upright, head down, in the tray.'
- `hd_wbn_three:661818178:public` score 6.43 steps 1200 force 27 N: k 1/3, progress 1.00, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `hd_wbn_three:1136616845:public` score 6.43 steps 1200 force 38 N: k 1/3, progress 1.00, plans 2, 3 policy exceptions (restarted) | instr 'Put the washer over the largest hole, the bolt through it, and the nut in its pocket.'

### insert (3)
- `hd_n24_edge_2dec:740719036:eval` score 4.2 steps 1200 force 14 N: policy believed done; k 0/1, progress 0.98, plans 6 | instr 'Put the smallest nut in its pocket.'
- `hd_b30n36_nf:82619563:public` score 9.64 steps 1200 force 57 N: policy believed done; k 1/2, progress 1.00, plans 1 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_b30n36_nf:1816077662:public` score 9.64 steps 1200 force 136 N: policy believed done; k 1/2, progress 1.00, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'

### perceive (2)
- `hd_tray_three:2106241453:public` score 5.0 steps 1200 force 66 N: goal part bolt_m16x50 not detected; seen ['washer_m33', 'nut_m30', 'nut_m24', 'clutter']; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_bn_var:34290439:public` score 7.5 steps 1200 force 6 N: goal part nut_m24 not detected; seen ['bolt_m30x100', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'

### grasp (2)
- `hd_b30_thru_w33:1984304028:public` score 7.5 steps 1200 force 30 N: k 1/2, progress 0.00, plans 1, 3 policy exceptions (restarted) | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `bolt_and_nut_to_fixture:1607750981:public` score 0.02 steps 1200 force 20 N: diverged 6; k 0/2, progress 0.01, plans 9 | instr 'Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.'

