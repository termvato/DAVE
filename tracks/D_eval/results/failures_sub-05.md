# Failure mining: sub-05 (dev, hard)

Files: sub-05_dev_r4_safe_152335.json, sub-05_hard_r4_152058.json. Episodes 216, failed 65. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | verify | 22 | 17 / 5 | 332.3 | g_w33_on_b30 x4, g_b16_hole_d24 x2, syn_two_bolts x2, syn_nut24_pocket x2 | all goals met at some point but not held at the end (displaced later, not at rest) |
| 2 | safety | 11 | 0 / 11 | 161.4 | g_b30_hole_d16 x2, syn_two_bolts x2, syn_bolt_nut_big x2, bolt_and_nut_to_fixture x1 | protective stop (>150 N etc.): slower contact, check transit clearance with the held part |
| 3 | plan | 7 | 7 / 0 | 112.7 | hd_b30_thru_w33 x3, g_b30_hole_d16 x1, g_n36_pocket_d24 x1, hd_two_nuts x1 | twin found no plan / predicted failure and the policy held |
| 4 | transport | 6 | 5 / 1 | 88.2 | g_b16n24 x2, hd_wbn_three x2, g_b30n30_nf x1, hd_bolt_stand_tray x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 5 | size | 4 | 4 / 0 | 61.9 | hd_two_bolts x1, hd_nut_var x1, hd_two_nuts x1, hd_nut_and_tray x1 | part size misclassified (same kind, other size): size measurement / identity lock |
| 6 | grasp | 4 | 3 / 1 | 52.4 | syn_bolt_nut_big x2, bolt_and_nut_to_fixture x1, hd_b30_thru_w33 x1 | goal part never moved: grasp missed or plan never executed |
| 7 | goal | 3 | 3 / 0 | 51.6 | hd_tray_three x3 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 8 | decoy | 3 | 3 / 0 | 49.5 | hd_bolt_var x2, hd_n24_edge_2dec x1 | a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong) |
| 9 | insert | 3 | 3 / 0 | 41.2 | hd_b30n36_nf x2, hd_n24_edge_2dec x1 | part in the seat region but not seated (tilt, jam, not released) |
| 10 | perceive | 2 | 2 / 0 | 30.0 | hd_tray_three x1, hd_bn_var x1 | fixture fit or part detection missed the goal part |

## Episodes by stage

### verify (22)
- `hd_n24_edge_2dec:1275962459:public` score 0.93 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 2 plan(s) the twin predicted to fail; k 0/1, progress 0.22, plans 2 | instr 'Put the smallest nut in its pocket.'
- `hd_n24_edge_2dec:240028610:public` score 1.46 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 2 plan(s) the twin predicted to fail; k 0/1, progress 0.34, plans 2 | instr 'Put the smallest nut in its pocket.'
- `syn_nut24_pocket:918820162:public` score 1.01 steps 1200 force 14 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 2 plan(s) the twin predicted to fail; k 0/1, progress 0.23, plans 2 | instr 'Put the nut in its matching hex pocket.'
- `syn_nut24_pocket:918820162:public:safe` score 1.01 steps 1200 force 14 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 2 plan(s) the twin predicted to fail; k 0/1, progress 0.23, plans 2 | instr 'Put the nut in its matching hex pocket.'
- `g_w33_on_b30:2090651941:public` score 0.0 steps 1200 force 63 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2020298022:eval` score 0.0 steps 1200 force 98 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2090651941:public:safe` score 0.0 steps 1200 force 63 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `g_w33_on_b30:2020298022:eval:safe` score 0.0 steps 1200 force 98 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 1 | instr 'Slide the washer over the standing bolt.'
- `hd_nut_var:1613239869:public` score 0.64 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.15, plans 1 | instr 'Seat the smallest hex nut in the pocket that matches it and leave the other nut.'
- `hd_w33_on_b30:1384911661:public` score 0.0 steps 1200 force 73 N: policy believed done but goal not met (goal part washer_m33 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 1 | instr 'Put the washer on the bolt.'
- `g_b16_hole_d24:809673153:public` score 0.0 steps 1200 force 43 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 2 | instr 'Put the smaller of the two bolts in its matching hole.'
- `g_b16_hole_d24:809673153:public:safe` score 0.0 steps 1200 force 43 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.00, plans 2 | instr 'Put the smaller of the two bolts in its matching hole.'
- `syn_two_bolts:594562656:public` score 0.11 steps 1200 force 951 N: policy believed done but goal not met; executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.03, plans 1 | instr 'Insert the larger bolt into the hole that matches its size.'
- `syn_two_bolts:1780649285:eval` score 2.14 steps 1200 force 174 N: policy believed done but goal not met; executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.50, plans 1 | instr 'Insert the larger bolt into the hole that matches its size.'
- `hd_b30_stand_d24:2099503056:public` score 2.63 steps 1200 force 62 N: policy believed done but goal not met; executed 1 plan(s) the twin predicted to fail; k 0/1, progress 0.61, plans 2 | instr 'Put the biggest bolt upright in its hole.'
- `g_b16n24:661845862:public:safe` score 7.5 steps 1200 force 9 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b16n24:661845862:public` score 7.5 steps 1200 force 9 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); executed 1 plan(s) the twin predicted to fail; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_bn_var:246916993:eval` score 7.64 steps 1200 force 91 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); executed 3 plan(s) the twin predicted to fail; k 1/2, progress 0.07, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_two_bolts:571274500:public` score 8.98 steps 1200 force 142 N: policy believed done but goal not met (goal part bolt_m24x70 not seen in the last survey); executed 4 plan(s) the twin predicted to fail; k 1/2, progress 0.69, plans 5 | instr 'Each bolt goes into the hole of its size.'
- `hd_bn_var:775666826:public` score 9.49 steps 1200 force 25 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); executed 2 plan(s) the twin predicted to fail; k 1/2, progress 0.93, plans 3 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_b30n36_nf:686691815:eval` score 8.39 steps 1200 force 661 N: policy believed done but goal not met (goal part bolt_m30x100 not seen in the last survey); executed 3 plan(s) the twin predicted to fail; k 1/2, progress 0.41, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'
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

### plan (7)
- `g_n36_pocket_d24:1399163294:public` score 0.4 steps 1200 force 223 N: holds 1, failed plans 3; k 0/1, progress 0.09, plans 3 | instr 'Put the larger nut in its hex pocket.'
- `hd_b30_thru_w33:1454698388:public` score 7.5 steps 1200 force 41 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1816249862:public` score 7.5 steps 1200 force 31 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_b30_thru_w33:1699116031:eval` score 7.5 steps 1200 force 20 N: holds 1, failed plans 1; k 1/2, progress 0.00, plans 1 | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `hd_two_nuts:1604906820:public` score 7.64 steps 1200 force 246 N: holds 1, failed plans 3; k 1/2, progress 0.07, plans 3 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `g_b30_hole_d16:1858667889:eval` score 3.65 steps 1200 force 258 N: holds 1, failed plans 2; k 0/1, progress 0.85, plans 2 | instr 'Put the larger of the two bolts in its matching hole.'
- `hd_wbn_three:1952200956:public` score 5.27 steps 1200 force 31 N: holds 1, failed plans 2; k 1/3, progress 0.19, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'

### transport (6)
- `hd_bolt_stand_tray:19319236:public` score 3.6 steps 1200 force 48 N: k 0/1, progress 0.84, plans 8 | instr 'Put the bolt upright, head down, in the tray.'
- `g_b16n24:1765359293:public:safe` score 1.38 steps 1200 force 62 N: k 0/2, progress 0.65, plans 7 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b16n24:1765359293:public` score 1.38 steps 1200 force 62 N: k 0/2, progress 0.65, plans 7 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `hd_wbn_three:661818178:public` score 6.43 steps 1200 force 27 N: k 1/3, progress 1.00, plans 2 | instr 'Washer on the big hole, bolt through the washer, then the nut into its hex pocket.'
- `hd_wbn_three:1136616845:public` score 6.43 steps 1200 force 38 N: k 1/3, progress 1.00, plans 2, 3 policy exceptions (restarted) | instr 'Put the washer over the largest hole, the bolt through it, and the nut in its pocket.'
- `g_b30n30_nf:2076524182:public` score 8.75 steps 1200 force 583 N: k 1/2, progress 0.59, plans 7 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'

### size (4)
- `hd_nut_var:975314089:public` score 0.22 steps 1200 force 18 N: goal part nut_m30 planned as nut_m30#2; seen ['nut_m30', 'nut_m30', 'clutter', 'clutter']; k 0/1, progress 0.05, plans 8 | instr 'Seat the medium hex nut in the pocket that matches it and leave the other nut.'
- `hd_nut_and_tray:617598470:eval` score 7.5 steps 1200 force 19 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'nut_m36', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 8 | instr 'Nut into its pocket, bolt into the tray.'
- `hd_two_nuts:880008393:eval` score 7.62 steps 1200 force 22 N: goal part nut_m30 planned as nut_m36; seen ['nut_m36', 'nut_m24', 'bolt_m16x50', 'clutter', 'clutter', 'clutter', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50', 'bolt_m16x50']; k 1/2, progress 0.06, plans 1 | instr 'Seat both nuts in their hex pockets.' (log align +1)
- `hd_two_bolts:2146380783:public` score 0.0 steps 1200 force 0 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'bolt_m16x50']; k 0/2, progress 0.00, plans 8 | instr 'Each bolt goes into the hole of its size.'

### grasp (4)
- `hd_b30_thru_w33:1984304028:public` score 7.5 steps 1200 force 30 N: k 1/2, progress 0.00, plans 1, 3 policy exceptions (restarted) | instr 'Lay the washer over the largest hole, then push the bolt through it.'
- `syn_bolt_nut_big:2094928530:public` score 7.5 steps 1200 force 5 N: k 1/2, progress 0.00, plans 6 | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `syn_bolt_nut_big:2094928530:public:safe` score 7.5 steps 1200 force 5 N: k 1/2, progress 0.00, plans 6 | instr 'Insert the bolt into its hole and seat the nut in its hex pocket.'
- `bolt_and_nut_to_fixture:1607750981:public` score 0.02 steps 1200 force 20 N: diverged 6; k 0/2, progress 0.01, plans 9 | instr 'Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.'

### goal (3)
- `hd_tray_three:403699882:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/3, progress 0.00, plans 0 | instr 'Put all three parts in the tray.'
- `hd_tray_three:1111659165:public` score 5.0 steps 1200 force 68 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_tray_three:1182249025:eval` score 5.0 steps 1200 force 54 N: goal bolt_m16x50->tray missing from planned goals [('washer_m33', 'tray')]; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'

### decoy (3)
- `hd_n24_edge_2dec:103843470:public` score 0.0 steps 1200 force 8 N: planned nut_m30 (the decoy: size swap or modifier misread) instead of nut_m24; k 0/1, progress 0.00, plans 8 | instr 'Put the smallest nut in its pocket.'
- `hd_bolt_var:598421521:public` score 0.0 steps 1200 force 52 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 6 | instr 'Insert the medium bolt into the hole that fits it.'
- `hd_bolt_var:1390728589:public` score 0.0 steps 1200 force 48 N: planned bolt_m30x100 (the decoy: size swap or modifier misread) instead of bolt_m24x70; k 0/1, progress 0.00, plans 7 | instr 'Insert the medium bolt into the hole that fits it.'

### insert (3)
- `hd_n24_edge_2dec:740719036:eval` score 4.2 steps 1200 force 14 N: policy believed done; k 0/1, progress 0.98, plans 6 | instr 'Put the smallest nut in its pocket.'
- `hd_b30n36_nf:82619563:public` score 9.64 steps 1200 force 57 N: policy believed done; k 1/2, progress 1.00, plans 1 | instr 'First the nut, then the bolt, each in its own seat.'
- `hd_b30n36_nf:1816077662:public` score 9.64 steps 1200 force 136 N: policy believed done; k 1/2, progress 1.00, plans 3 | instr 'First the nut, then the bolt, each in its own seat.'

### perceive (2)
- `hd_tray_three:2106241453:public` score 5.0 steps 1200 force 66 N: goal part bolt_m16x50 not detected; seen ['washer_m33', 'nut_m30', 'nut_m24', 'clutter']; k 1/3, progress 0.00, plans 1 | instr 'Clear the bolt, the nut and the washer into the tray.'
- `hd_bn_var:34290439:public` score 7.5 steps 1200 force 6 N: goal part nut_m24 not detected; seen ['bolt_m30x100', 'clutter', 'clutter']; k 1/2, progress 0.00, plans 2 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'

