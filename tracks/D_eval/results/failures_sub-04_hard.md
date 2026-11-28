# Failure mining: sub-04 (hard)

Files: sub-04_hard_r4_151827.json. Episodes 72, failed 42. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | decoy | 11 | 11 / 0 | 186.6 | hd_two_bolts x4, hd_bolt_var x3, hd_two_nuts x2, hd_nut_var x1 | a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong) |
| 2 | goal | 9 | 9 / 0 | 153.6 | hd_tray_three x3, hd_b30n36_nf x3, hd_bolt_var x1, hd_two_nuts x1 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 3 | plan | 6 | 6 / 0 | 98.5 | hd_w33_on_b30 x4, hd_b30_thru_w33 x1, hd_bn_dec x1 | twin found no plan / predicted failure and the policy held |
| 4 | verify | 6 | 6 / 0 | 84.7 | hd_b30_stand_d24 x2, hd_n24_edge_2dec x2, bolt_and_nut_to_fixture x1, hd_nut_var x1 | all goals met at some point but not held at the end (displaced later, not at rest) |
| 5 | transport | 5 | 5 / 0 | 76.2 | hd_wbn_three x3, hd_bolt_stand_tray x1, hd_b30n36_nf x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 6 | size | 2 | 2 / 0 | 31.9 | hd_two_nuts x1, hd_nut_and_tray x1 | part size misclassified (same kind, other size): size measurement / identity lock |
| 7 | perceive | 2 | 2 / 0 | 30.2 | hd_tray_three x1, hd_bn_var x1 | fixture fit or part detection missed the goal part |
| 8 | grasp | 1 | 1 / 0 | 19.3 | hd_nut_var x1 | goal part never moved: grasp missed or plan never executed |

## Episodes by stage

### decoy (11)
- `hd_nut_var:55369861:eval` score 0.0 steps 1200 force 28 N: planned nut_m36 (the decoy: size swap or modifier misread) instead of nut_m30; k 0/1, progress 0.00, plans 2 | instr 'Seat the medium hex nut in the pocket that matches it and leave the other nut.'
- `hd_bolt_var:374445199:public` score 0.0 steps 1200 force 46 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 1 | instr 'Insert the medium bolt into the hole that fits it.' (log align +1)
- `hd_bolt_var:598421521:public` score 0.0 steps 1200 force 39 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 1 | instr 'Insert the medium bolt into the hole that fits it.' (log align +1)
- `hd_bolt_var:1390728589:public` score 0.0 steps 1200 force 50 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 2 | instr 'Insert the medium bolt into the hole that fits it.' (log align +1)
- `hd_two_bolts:2146380783:public` score 0.0 steps 1200 force 0 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 0/2, progress 0.00, plans 8 | instr 'Each bolt goes into the hole of its size.'
- `hd_two_bolts:53391060:public` score 7.5 steps 1200 force 6 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 1/2, progress 0.00, plans 1 | instr 'Each bolt goes into the hole of its size.'
- `hd_two_bolts:571274500:public` score 7.5 steps 1200 force 99 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 1/2, progress 0.00, plans 2 | instr 'Each bolt goes into the hole of its size.'
- `hd_two_bolts:516061624:eval` score 7.5 steps 1200 force 8 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 1/2, progress 0.00, plans 1 | instr 'Each bolt goes into the hole of its size.'
- `hd_two_nuts:369839656:public` score 7.5 steps 1200 force 13 N: planned nut_m36 (the decoy: size swap or modifier misread) instead of nut_m30; k 1/2, progress 0.00, plans 1 | instr 'Each nut goes flat into its own pocket.' (log align +1)
- `hd_two_nuts:1604906820:public` score 7.5 steps 1200 force 11 N: planned nut_m36 (the decoy: size swap or modifier misread) instead of nut_m30; k 1/2, progress 0.00, plans 1 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_n24_edge_2dec:103843470:public` score 0.0 steps 1200 force 30 N: planned nut_m30 (the decoy: size swap or modifier misread) instead of nut_m24; k 0/1, progress 0.00, plans 2 | instr 'Put the smallest nut in its pocket.'

### goal (9)
- `hd_bolt_var:888082567:eval` score 0.0 steps 1200 force 43 N: goal bolt_m24x70->bore_m24 missing from planned goals []; k 0/1, progress 0.00, plans 0 | instr 'Insert the medium bolt into the hole that fits it.' (log align +1)
- `hd_tray_three:403699882:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/3, progress 0.00, plans 0 | instr 'Put all three parts in the tray.'
- `hd_b30n36_nf:686691815:eval` score 0.0 steps 1200 force 80 N: goal nut_m36->hex_m36 missing from planned goals [('bolt_m30x100', 'bore_m30')]; k 0/2, progress 0.00, plans 8 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_b30n36_nf:1816077662:public` score 0.08 steps 1200 force 178 N: goal nut_m36->hex_m36 missing from planned goals [('bolt_m30x100', 'bore_m30')]; k 0/2, progress 0.04, plans 5 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_b30n36_nf:82619563:public` score 2.14 steps 1200 force 65 N: goal nut_m36->hex_m36 missing from planned goals [('bolt_m30x100', 'bore_m30')]; k 0/2, progress 1.00, plans 1 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_tray_three:1111659165:public` score 5.0 steps 1200 force 106 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_tray_three:1182249025:eval` score 5.0 steps 1200 force 105 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_two_nuts:1520057727:public` score 7.5 steps 1200 force 12 N: goal nut_m30->hex_m30 missing from planned goals []; k 1/2, progress 0.00, plans 0 | instr 'Each nut goes flat into its own pocket.' (log align +1)
- `hd_bn_var:766878792:public` score 0.0 steps 1200 force 0 N: goal bolt_m24x70->bore_m24 missing from planned goals []; k 0/2, progress 0.00, plans 0 | instr 'Seat both parts in the fixture where they fit.'

### plan (6)
- `hd_w33_on_b30:1005828239:public` score 0.0 steps 1200 force 0 N: holds 1, failed plans 0; k 0/1, progress 0.00, plans 0 | instr 'Drop the big washer over the standing bolt.'
- `hd_w33_on_b30:1016362914:public` score 0.0 steps 1200 force 0 N: holds 1, failed plans 0; k 0/1, progress 0.00, plans 0 | instr 'Put the washer on the bolt.'
- `hd_w33_on_b30:1384911661:public` score 0.0 steps 1200 force 0 N: holds 1, failed plans 0; k 0/1, progress 0.00, plans 0 | instr 'Put the washer on the bolt.'
- `hd_w33_on_b30:1106282734:eval` score 0.0 steps 1200 force 144 N: holds 1, failed plans 0; k 0/1, progress 0.00, plans 0 | instr 'Put the washer on the bolt.'
- `hd_bn_dec:499377169:public` score 0.0 steps 1200 force 959 N: holds 1, failed plans 15; k 0/2, progress 0.00, plans 15 | instr 'Small bolt into its hole, big nut into its pocket; leave the rest.'
- `hd_b30_thru_w33:1699116031:eval` score 7.5 steps 1200 force 268 N: holds 1, failed plans 2; k 1/2, progress 0.00, plans 2 | instr 'Lay the washer over the largest hole, then push the bolt through it.'

### verify (6)
- `hd_nut_var:1613239869:public` score 0.75 steps 1200 force 8 N: policy believed done but goal not met; k 0/1, progress 0.18, plans 2 | instr 'Seat the smallest hex nut in the pocket that matches it and leave the other nut.'
- `hd_b30_stand_d24:2099503056:public` score 2.58 steps 1200 force 149 N: policy believed done but goal not met; k 0/1, progress 0.60, plans 2 | instr 'Put the biggest bolt upright in its hole.'
- `hd_b30_stand_d24:1034550175:public` score 2.79 steps 1200 force 256 N: policy believed done but goal not met; k 0/1, progress 0.65, plans 2 | instr 'Put the biggest bolt upright in its hole.'
- `hd_n24_edge_2dec:740719036:eval` score 1.13 steps 1200 force 74 N: policy believed done but goal not met; k 0/1, progress 0.26, plans 4 | instr 'Put the smallest nut in its pocket.'
- `hd_n24_edge_2dec:240028610:public` score 1.28 steps 1200 force 8 N: policy believed done but goal not met; k 0/1, progress 0.30, plans 3 | instr 'Put the smallest nut in its pocket.'
- `bolt_and_nut_to_fixture:1420443176:eval` score 7.5 steps 1200 force 93 N: policy believed done but goal not met; k 1/2, progress 0.00, plans 1 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### transport (5)
- `hd_bolt_stand_tray:19319236:public` score 3.6 steps 1200 force 142 N: k 0/1, progress 0.84, plans 7 | instr 'Put the bolt upright, head down, in the tray.'
- `hd_b30n36_nf:458919936:public` score 3.75 steps 1200 force 153 N: k 0/2, progress 1.75, plans 8 | instr 'Seat the nut in its pocket first, then the bolt in its hole.'
- `hd_wbn_three:1952200956:public` score 5.4 steps 1200 force 195 N: k 1/3, progress 0.28, plans 9 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `hd_wbn_three:661818178:public` score 6.43 steps 1200 force 103 N: k 1/3, progress 1.00, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `hd_wbn_three:1136616845:public` score 6.58 steps 1200 force 14 N: k 1/3, progress 1.11, plans 4, 1 policy exceptions (restarted) | instr 'Put the washer over the largest hole, the bolt through it, and the nut in its pocket.'

### size (2)
- `hd_two_nuts:880008393:eval` score 7.5 steps 1200 force 12 N: goal part nut_m30 planned as nut_m36; seen ['nut_m36', 'nut_m24', 'bolt_m16x50', 'clutter', 'clutter', 'clutter', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50']; k 1/2, progress 0.00, plans 1 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_nut_and_tray:617598470:eval` score 7.5 steps 1200 force 40 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'nut_m36', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 8 | instr 'Nut into its pocket, bolt into the tray.'

### perceive (2)
- `hd_tray_three:2106241453:public` score 5.0 steps 1200 force 87 N: goal part bolt_m16x50 not detected; seen ['washer_m33', 'nut_m30', 'nut_m24', 'clutter']; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_bn_var:34290439:public` score 7.5 steps 1200 force 138 N: goal part nut_m24 not detected; seen ['bolt_m30x100', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'

### grasp (1)
- `hd_nut_var:975314089:public` score 0.08 steps 1200 force 57 N: diverged 7; k 0/1, progress 0.02, plans 8 | instr 'Seat the medium hex nut in the pocket that matches it and leave the other nut.'

