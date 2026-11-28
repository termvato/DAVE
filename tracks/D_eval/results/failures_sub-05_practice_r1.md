# Failure mining: sub-05 (practice)

Files: sub-05_practice_r4_round1_152943.json. Episodes 72, failed 20. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | goal | 6 | 6 / 0 | 106.3 | g_b24_in_bore30 x3, g_n24_in_m30 x3 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 2 | verify | 4 | 4 / 0 | 75.0 | g_n24_pocket_d36 x2, g_n24_pocket x1, g_n24_in_m30 x1 | policy believed the task done but it was not (goal part lost from view, seat looked occupied), or goals met but not held |
| 3 | plan | 3 | 3 / 0 | 43.5 | g_b16_hole x1, g_b30n30_bf x1, g_b30n36_nf x1 | twin found no plan / predicted failure and the policy held |
| 4 | grasp | 2 | 2 / 0 | 33.7 | g_b16_hole x1, g_b24_in_bore30 x1 | goal part never moved: grasp missed or plan never executed |
| 5 | insert | 2 | 2 / 0 | 32.9 | g_n24_pocket x1, g_b16n24_nf x1 | part in the seat region but not seated (tilt, jam, not released) |
| 6 | decoy | 2 | 2 / 0 | 30.4 | g_b16_hole_d24 x2 | a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong) |
| 7 | transport | 1 | 1 / 0 | 9.3 | bolt_and_nut_to_fixture x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |

## Episodes by stage

### goal (6)
- `g_b24_in_bore30:1263936873:public` score 0.0 steps 1200 force 4 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 1 | instr 'Insert the bolt into the largest hole.'
- `g_b24_in_bore30:1899070600:public` score 0.0 steps 1200 force 12 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 2 | instr 'Insert the bolt into the largest hole.'
- `g_b24_in_bore30:219635091:eval` score 0.0 steps 1200 force 11 N: bolt_m24x70 planned to bore_m24, task wants bore_m30; k 0/1, progress 0.00, plans 2 | instr 'Insert the bolt into the largest hole.'
- `g_n24_in_m30:1385501236:public` score 0.7 steps 1200 force 1 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.16, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m30:174379265:eval` score 0.84 steps 1200 force 2 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.20, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m30:26648705:public` score 1.46 steps 1200 force 2 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.34, plans 1 | instr 'Seat the nut in the middle hex pocket.'

### verify (4)
- `g_n24_pocket:1656149184:public` score 0.12 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.03, plans 2 | instr 'Put the nut in its hex pocket.'
- `g_n24_pocket_d36:463209527:public` score 0.26 steps 1200 force 5 N: policy believed done but goal not met; twin predicted failure for 7 plan(s) in this episode; k 0/1, progress 0.06, plans 7 | instr 'Put the smaller nut in its hex pocket.'
- `g_n24_pocket_d36:1552347276:public` score 1.43 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.33, plans 2 | instr 'Put the smaller nut in its hex pocket.'
- `g_n24_in_m30:505898332:public` score 0.28 steps 1200 force 10 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.06, plans 1 | instr 'Seat the nut in the middle hex pocket.'

### plan (3)
- `g_b16_hole:2011430227:public` score 1.26 steps 1200 force 112 N: holds 1, failed plans 2; k 0/1, progress 0.29, plans 2 | instr 'Put the bolt in its matching hole.'
- `g_b30n30_bf:1640226757:public` score 2.14 steps 1200 force 28 N: holds 1, failed plans 5; k 0/2, progress 1.00, plans 5 | instr 'Insert the bolt into its hole first, then seat the nut in its hex pocket.'
- `g_b30n36_nf:596315166:public` score 7.5 steps 1200 force 5 N: holds 1, failed plans 3; k 1/2, progress 0.00, plans 3 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'

### grasp (2)
- `g_b24_in_bore30:1408686522:public` score 0.0 steps 1200 force 0 N: diverged 8; k 0/1, progress 0.00, plans 8 | instr 'Insert the bolt into the largest hole.'
- `g_b16_hole:1631766061:public` score 0.0 steps 1200 force 17 N: diverged 8; k 0/1, progress 0.00, plans 8 | instr 'Put the bolt in its matching hole.'

### insert (2)
- `g_n24_pocket:2042919890:eval` score 4.18 steps 1200 force 1 N: k 0/1, progress 0.97, plans 8 | instr 'Put the nut in its hex pocket.'
- `g_b16n24_nf:1276386659:public` score 4.23 steps 1200 force 103 N: policy believed done; k 0/2, progress 1.97, plans 5 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'

### decoy (2)
- `g_b16_hole_d24:762781244:public` score 0.0 steps 1200 force 5 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 0/1, progress 0.00, plans 8 | instr 'Put the smaller of the two bolts in its matching hole.'
- `g_b16_hole_d24:1259044552:public` score 0.0 steps 1200 force 46 N: planned bolt_m24x70 (the decoy: size swap or modifier misread) instead of bolt_m16x50; k 0/1, progress 0.00, plans 1 | instr 'Put the smaller of the two bolts in its matching hole.'

### transport (1)
- `bolt_and_nut_to_fixture:1823276178:public` score 7.98 steps 1200 force 123 N: k 1/2, progress 0.22, plans 5 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

