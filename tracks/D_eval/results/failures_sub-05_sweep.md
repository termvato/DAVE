# Failure mining: sub-05 (sweep)

Files: sub-05_sweep_r4_154119.json. Episodes 104, failed 34. [measured] stages from engine score decomposition + policy log; 'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).

## Ranked causes

| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |
|---|---|---|---|---|---|---|
| 1 | verify | 8 | 8 / 0 | 137.7 | s_n24_edge_tray x3, s_stand_tray_m16 x2, s_stand_tray_m30 x2, s_b24_leaning x1 | policy believed the task done but it was not (goal part lost from view, seat looked occupied), or goals met but not held |
| 2 | perceive | 7 | 7 / 0 | 121.1 | s_wash_ypos_tray x4, s_loc_ypos_near x2, s_n24_edge_tray x1 | fixture fit or part detection missed the goal part |
| 3 | transport | 6 | 6 / 0 | 98.3 | s_stand_tray_m16 x2, s_stand_tray_m30 x2, s_three_bolts x1, s_var_kinds x1 | part moved but ended outside its seat region (dropped, knocked, mis-placed) |
| 4 | goal | 5 | 5 / 0 | 89.4 | s_all_tray4 x4, s_var_kinds x1 | instruction or goal image read wrong (seat, count, washer/on, order) |
| 5 | plan | 4 | 4 / 0 | 71.2 | s_m24_thru_w33 x4 | twin found no plan / predicted failure and the policy held |
| 6 | size | 4 | 4 / 0 | 60.3 | s_loc_ypos_near x1, s_b16_standing x1, s_b24_leaning x1, s_three_bolts x1 | part size misclassified (same kind, other size): size measurement / identity lock |

## Episodes by stage

### verify (8)
- `s_n24_edge_tray:1706763282:eval` score 0.02 steps 1200 force 1 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 1 plan(s) in this episode; k 0/1, progress 0.00, plans 1 | instr 'Put the nut in the tray.'
- `s_n24_edge_tray:1763131190:public` score 0.67 steps 1200 force 9 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.16, plans 2 | instr 'Put the nut in the tray.'
- `s_n24_edge_tray:927308133:public` score 0.78 steps 1200 force 9 N: policy believed done but goal not met (goal part nut_m24 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.18, plans 2 | instr 'Put the nut in the tray.'
- `s_stand_tray_m30:1364275210:public` score 3.47 steps 1200 force 85 N: policy believed done but goal not met (goal part bolt_m30x100 not seen in the last survey); k 0/1, progress 0.81, plans 1 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m30:1621048095:eval` score 3.45 steps 1200 force 48 N: policy believed done but goal not met (goal part bolt_m30x100 not seen in the last survey); k 0/1, progress 0.81, plans 2 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m16:1857332997:public` score 3.84 steps 1200 force 23 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); k 0/1, progress 0.90, plans 2 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m16:694836025:eval` score 3.85 steps 1200 force 27 N: policy believed done but goal not met (goal part bolt_m16x50 not seen in the last survey); k 0/1, progress 0.90, plans 1 | instr 'Put the bolt upright in the tray, head down.'
- `s_b24_leaning:1952938085:public` score 0.0 steps 1200 force 73 N: policy believed done but goal not met (goal part bolt_m24x70 not seen in the last survey); twin predicted failure for 2 plan(s) in this episode; k 0/1, progress 0.00, plans 2 | instr 'Insert the bolt into its hole.'

### perceive (7)
- `s_wash_ypos_tray:1864750299:public` score 0.0 steps 1200 force 0 N: goal part washer_m33 not detected; seen ['clutter']; k 0/1, progress 0.00, plans 0 | instr 'Put the washer in the tray.'
- `s_wash_ypos_tray:474187854:public` score 0.0 steps 1200 force 0 N: goal part washer_m33 not detected; seen ['clutter', 'clutter']; k 0/1, progress 0.00, plans 0 | instr 'Put the washer in the tray.'
- `s_wash_ypos_tray:1358366415:public` score 0.0 steps 1200 force 0 N: goal part washer_m33 not detected; seen ['clutter', 'clutter']; k 0/1, progress 0.00, plans 0 | instr 'Put the washer in the tray.'
- `s_wash_ypos_tray:1791262457:eval` score 0.0 steps 1200 force 45 N: goal part washer_m33 not detected; seen ['nut_m36', 'clutter', 'clutter', 'clutter']; k 0/1, progress 0.00, plans 1 | instr 'Put the washer in the tray.'
- `s_n24_edge_tray:133024927:public` score 0.0 steps 1200 force 0 N: goal part nut_m24 not detected; seen ['clutter', 'clutter', 'clutter']; k 0/1, progress 0.00, plans 0 | instr 'Put the nut in the tray.'
- `s_loc_ypos_near:1123095258:public` score 0.0 steps 1200 force 57 N: goal part bolt_m24x70 not detected; seen ['clutter', 'clutter', 'washer_m33']; k 0/1, progress 0.00, plans 1 | instr 'Put the bolt in the hole that fits it.'
- `s_loc_ypos_near:1677950381:eval` score 0.0 steps 1200 force 0 N: goal part bolt_m24x70 not detected; seen ['clutter', 'nut_m24', 'clutter', 'clutter']; k 0/1, progress 0.00, plans 1 | instr 'Put the bolt in the hole that fits it.'

### transport (6)
- `s_var_kinds:975560481:public` score 2.46 steps 1200 force 176 N: k 0/1, progress 0.57, plans 8 | instr 'Put the part in its seat on the fixture.'
- `s_stand_tray_m30:1467789441:public` score 3.47 steps 1200 force 37 N: k 0/1, progress 0.81, plans 8 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m30:1514843627:public` score 3.49 steps 1200 force 28 N: k 0/1, progress 0.81, plans 8 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m16:1788276668:public` score 3.86 steps 1200 force 24 N: k 0/1, progress 0.90, plans 8 | instr 'Put the bolt upright in the tray, head down.'
- `s_stand_tray_m16:1663421232:public` score 3.86 steps 1200 force 25 N: k 0/1, progress 0.90, plans 8 | instr 'Put the bolt upright in the tray, head down.'
- `s_three_bolts:1535242651:public` score 10.21 steps 1200 force 157 N: k 2/3, progress 0.15, plans 6 | instr 'Insert every bolt into its matching hole.'

### goal (5)
- `s_var_kinds:1194845628:public` score 0.0 steps 1200 force 0 N: goal bolt_m30x100->bore_m30 missing from planned goals []; k 0/1, progress 0.00, plans 0 | instr 'Put the part in its seat on the fixture.'
- `s_all_tray4:643353127:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/4, progress 0.00, plans 0 | instr 'Clear everything into the tray.'
- `s_all_tray4:2102919956:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/4, progress 0.00, plans 0 | instr 'Clear everything into the tray.'
- `s_all_tray4:1816351972:public` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/4, progress 0.00, plans 0 | instr 'Clear everything into the tray.'
- `s_all_tray4:2042220771:eval` score 0.0 steps 1200 force 0 N: goal bolt_m16x50->tray missing from planned goals []; k 0/4, progress 0.00, plans 0 | instr 'Clear everything into the tray.'

### plan (4)
- `s_m24_thru_w33:2016705693:public` score 0.0 steps 1200 force 0 N: no plan executed; k 0/2, progress 0.00, plans 0, 3 policy exceptions (restarted) | instr "Lay the washer over the bolt's hole, then insert the bolt through it."
- `s_m24_thru_w33:217890634:public` score 0.0 steps 1200 force 0 N: no plan executed; k 0/2, progress 0.00, plans 0, 3 policy exceptions (restarted) | instr "Lay the washer over the bolt's hole, then insert the bolt through it."
- `s_m24_thru_w33:206254155:public` score 0.0 steps 1200 force 0 N: no plan executed; k 0/2, progress 0.00, plans 0, 3 policy exceptions (restarted) | instr "Lay the washer over the bolt's hole, then insert the bolt through it."
- `s_m24_thru_w33:435083346:eval` score 0.0 steps 1200 force 0 N: no plan executed; k 0/2, progress 0.00, plans 0, 3 policy exceptions (restarted) | instr "Lay the washer over the bolt's hole, then insert the bolt through it."

### size (4)
- `s_b16_standing:668834037:public` score 0.0 steps 1200 force 0 N: goal part bolt_m16x50 planned as bolt_m30x100; seen ['nut_m24', 'clutter', 'bolt_m30x100']; k 0/1, progress 0.00, plans 8 | instr 'Insert the bolt into its hole.'
- `s_loc_ypos_near:1710198080:public` score 0.0 steps 1200 force 0 N: goal part bolt_m24x70 planned as bolt_m16x50; seen ['bolt_m16x50']; k 0/1, progress 0.00, plans 8 | instr 'Put the bolt in the hole that fits it.'
- `s_b24_leaning:1691986030:public` score 0.0 steps 1200 force 2 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100']; k 0/1, progress 0.00, plans 3 | instr 'Insert the bolt into its hole.'
- `s_three_bolts:1154054152:public` score 10.0 steps 1200 force 49 N: goal part bolt_m24x70 planned as bolt_m30x100; seen ['bolt_m30x100', 'bolt_m30x100', 'bolt_m16x50', 'clutter', 'clutter']; k 2/3, progress 0.00, plans 1 | instr 'Insert every bolt into its matching hole.'

