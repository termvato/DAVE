# Failure mining: sub-05 (practice)

Files: sub-05_practice_r4_round2_153258.json. Episodes 72, failed 25. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | verify | 13 | 13 / 0 | 208.9 | g_n30_in_m36 x4, g_n24_in_m36 x4, bolt_and_nut_to_fixture x2, g_n24_in_m30 x2 | policy believed the task done but it was not (goal part lost from view, seat looked occupied), or goals met but not held |
| 2 | plan | 5 | 5 / 0 | 77.6 | g_b30n24_nf x2, g_b16_hole_d30 x1, g_b24_hole x1, g_b30n30_bf x1 | twin found no plan / predicted failure and the policy held |
| 3 | transport | 3 | 3 / 0 | 44.0 | g_b30n36 x2, g_b30n24_nf x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 4 | goal | 2 | 2 / 0 | 35.2 | g_n24_in_m30 x2 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 5 | perceive | 1 | 1 / 0 | 19.6 | g_n24_tray x1 | fixture fit or part detection missed the goal part |
| 6 | grasp | 1 | 1 / 0 | 15.8 | g_b16_hole_d30 x1 | goal part never moved: grasp missed or plan never executed |

## Episodes by stage

### verify (13)
- `g_n24_in_m30:208431012:eval` score 0.32 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); k 0/1, progress 0.07, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m36:1169110926:public` score 0.96 steps 1200 force 1 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.22, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_n24_in_m30:1582794245:public` score 1.32 steps 1200 force 2 N: policy believed done but goal not met; k 0/1, progress 0.31, plans 3 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m36:186451928:public` score 2.02 steps 1200 force 3 N: policy believed done but goal not met; twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.47, plans 2 | instr 'Seat the nut in the largest hex pocket.'
- `g_n30_in_m36:1107673846:public` score 2.9 steps 1200 force 2 N: policy believed done but goal not met (goal part nut_m30 not seen in the last survey); k 0/1, progress 0.68, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_n30_in_m36:364531422:public` score 3.01 steps 1200 force 2 N: policy believed done but goal not met (goal part nut_m30 not seen in the last survey); k 0/1, progress 0.70, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_n24_in_m36:1783944255:eval` score 2.98 steps 1200 force 2 N: policy believed done but goal not met; k 0/1, progress 0.69, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_n24_in_m36:823258319:public` score 3.11 steps 1200 force 2 N: policy believed done but goal not met; k 0/1, progress 0.73, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_b30n24_nf:1979665973:eval` score 3.12 steps 1200 force 13 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/2, progress 1.46, plans 5 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `g_n30_in_m36:362423063:public` score 3.16 steps 1200 force 2 N: policy believed done but goal not met (goal part nut_m30 not seen in the last survey); k 0/1, progress 0.74, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `g_n30_in_m36:1406177476:eval` score 3.34 steps 1200 force 2 N: policy believed done but goal not met (goal part nut_m30 not seen in the last survey); k 0/1, progress 0.78, plans 1 | instr 'Seat the nut in the largest hex pocket.'
- `bolt_and_nut_to_fixture:1482489257:public` score 7.5 steps 1200 force 156 N: policy believed done but goal not met; twin predicted failure for 1 plan(s) in this episode; k 1/2, progress 0.00, plans 3 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'
- `bolt_and_nut_to_fixture:2042781962:eval` score 7.5 steps 1200 force 169 N: policy believed done but goal not met; twin predicted failure for 2 plan(s) in this episode; k 1/2, progress 0.00, plans 3 | instr 'Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.'

### plan (5)
- `g_b30n24_nf:380575371:public` score 7.5 steps 1200 force 4 N: holds 1, failed plans 3; k 1/2, progress 0.00, plans 3 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `g_b30n24_nf:986541686:public` score 7.5 steps 1200 force 5 N: holds 1, failed plans 3; k 1/2, progress 0.00, plans 3 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `g_b16_hole_d30:144859383:public` score 0.0 steps 1200 force 24 N: holds 1, failed plans 3; k 0/1, progress 0.00, plans 3 | instr 'Put the smaller of the two bolts in its matching hole.'
- `g_b24_hole:575428624:public` score 0.0 steps 1200 force 5 N: holds 1, failed plans 3; k 0/1, progress 0.00, plans 3 | instr 'Put the bolt in its matching hole.'
- `g_b30n30_bf:1414775095:public` score 2.14 steps 1200 force 5 N: holds 1, failed plans 5; k 0/2, progress 1.00, plans 5 | instr 'Insert the bolt into its hole first, then seat the nut in its hex pocket.'

### transport (3)
- `g_b30n24_nf:1235719892:public` score 8.27 steps 1200 force 76 N: k 1/2, progress 0.36, plans 4 | instr 'Seat the nut in its hex pocket first, then insert the bolt into its hole.'
- `g_b30n36:201402529:public` score 1.83 steps 1200 force 163 N: k 0/2, progress 0.85, plans 8 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'
- `g_b30n36:672440286:public` score 8.55 steps 1200 force 113 N: k 1/2, progress 0.49, plans 8 | instr 'Put the bolt in its matching hole and the nut in its matching hex pocket.'

### goal (2)
- `g_n24_in_m30:203140950:public` score 1.07 steps 1200 force 1 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.25, plans 1 | instr 'Seat the nut in the middle hex pocket.'
- `g_n24_in_m30:1577813670:public` score 1.39 steps 1200 force 1 N: nut_m24 planned to hex_m24, task wants hex_m30; k 0/1, progress 0.32, plans 1 | instr 'Seat the nut in the middle hex pocket.'

### perceive (1)
- `g_n24_tray:1726085424:eval` score 0.0 steps 1200 force 0 N: goal part nut_m24 not detected; seen ['clutter', 'clutter', 'clutter']; k 0/1, progress 0.00, plans 0 | instr 'Put the nut in the tray.'

### grasp (1)
- `g_b16_hole_d30:1134692666:eval` score 0.0 steps 1200 force 0 N: diverged 8; k 0/1, progress 0.00, plans 8 | instr 'Put the smaller of the two bolts in its matching hole.'

