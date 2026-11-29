# Real-arm checks on the public fixture task

## Recorded placements

An independent reviewer checked the 44 audit rows and all six pairs of M24 images. The human hand guided the placements. The policy ran offline on the wrist images and measured joint angles from those demonstrations. [Independent review](https://github.com/termvato/DAVE/issues/50#issuecomment-7255149762) · [Released sub-32](https://github.com/termvato/dave-policy/tree/0026ec0cd65af527d6147bdaf82b44c73ce613a2) · [Recorded dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/39a058fa0a71ab0ae60dbdc14a83bab9e4964551)

| Visible part in target seat | Distinct placements | Final frame called occupied by the survey | Final frame confirmed by an image in the close-look check | Empty starting frame called occupied by the survey |
|---|---:|---:|---:|---:|
| M30 nut | 12 | 12 | 12/12 | 0 |
| M24 bolt | 6 | 3 | 3/6 | 0 |
| M30 bolt | 4 | 2 | No image requested in 4/4 | 0 |

The four M30 bolt pairs show why a verifier return value needs an image receipt. The requested pose was unreachable from the recorded joints, so the direct call returned occupied for all four empty starts and all four seated ends. The full policy ordinarily consults the survey before making that call.

All six M24 positives have an upright head visible in the upper bore. In the three misses, the projected bore center lay within approximately 2–4 pixels of the hand-marked center. The segmentation model labelled zero pixels in the bore region as a part. In the other three it labelled the whole region as a part. The occupancy failure therefore precedes the upright-head test with its 8 mm tolerance. [Paired images and segmentation overlays](m24-bore.png) · [44 results](seat_checks.csv) · [Visual labels](labels.csv)

A second replay used the same six M24 placements. In every recording the bolt was visibly seated one second before the end, and the bore was empty one second after the start. The verifier recognized 2/6 earlier positives and 0/6 empty controls. Both successes were also recognized at the final frame. Using either view would still recognize 3/6 placements. Episode 50 passed the earlier survey but failed the close-look test. The alternate poses differed from the requested camera orientation by 59–64 degrees. [Alternate-view results](m24_second_view.csv)

### Sampling and reproduction

We inspected first and final frames of all 29 single-stream JSON recordings annotated as successful fixture placements (episodes 30–58). We excluded episodes 33, 42 and 51 because the part was on the table at the endpoint, 44 because its visible part disagreed with the annotated task, 46 because a bolt lay across the fixture, and 48 and 56 because the final frame did not confirm the target was seated. Overlapping three-camera recordings were excluded to avoid double counting. The M16 bore had no confirmed seated positive. Labels were assigned from the photographs before reading any policy verdict. A visible upright head establishes that a bore appears occupied, without a measurement of insertion depth.

The policy's real-camera calibration and fixture selector used the recorded offset of (−21, −2) mm and the robust segmentation model on every labelled placement. The requested camera move was suppressed. We evaluated camera geometry at the actual recorded joints. Final M24 tool poses were 0.26–0.42 m from the requested pose, with orientation differences of 30–51 degrees. Direct verifier tests bypass the survey's call condition. Scores here measure image decisions at recorded views.

Extract the frames on a machine with PyArrow and OpenCV. Run the verifier in the judged policy image with the released policy checkout on PYTHONPATH and the sub-32 weight snapshot. The script validates both segmentation hashes against the published weights. [Weight snapshot](https://huggingface.co/termvato/DAVE-policy/tree/d4930d3ae0ba8c452779846079ec851642443f2b)

```sh
python extract.py DATASET frames
PYTHONPATH=/path/to/sub-32 python verify.py frames WEIGHTS audit
python extract.py DATASET alternate --alternate-m24
PYTHONPATH=/path/to/sub-32 python verify.py alternate WEIGHTS alternate-audit
```

## Cross-engine reference

Eren’s team ran sub-29 with the published sub-27 weights on fixture seed 1. MuJoCo scored 88.6 and finished in 468 steps. Isaac Sim 5.1 PhysX handled the free parts and pad contacts in the comparison, while MuJoCo ran the arm servo, cameras and scorer. Tao withdrew the initial report of a 40° M16 turn after switching how the bridge combines friction. In the rerun, both pad–part sliding friction (0.70) and part–fixture sliding friction (0.40) matched MuJoCo, and the bolt seated. Either contact change could have contributed to seating. The M30 nut then fell from the gripper during the fast carry at steps 440–450. Recovery attempts failed and the run scored 8.2. The rerun used simulation mode without optical noise. Part–table sliding friction was 1.10 in the Isaac rerun and 1.20 in MuJoCo. Pad–fixture friction was 0.40 and 0.70 respectively. [Initial run](https://github.com/termvato/DAVE/issues/50#issuecomment-7254823630) · [Tao’s corrected comparison](https://github.com/termvato/DAVE/issues/50#issuecomment-7255512326) · [Material definitions and pair coefficients](https://github.com/termvato/DAVE/issues/50#issuecomment-7255533782)

Ione’s separate sub-32 real-mode rehearsal finished 6/8 fixture starts and 8/8 tray starts at each of the two tested fixture positions. [Ione’s release rehearsal](https://github.com/termvato/DAVE/issues/52#issuecomment-7254927686)

## Sub-32 contact rehearsal

Two fixture starts went through four MuJoCo contact settings. Modal requested A10G, and the driver reported NVIDIA A10 on every run in the paired comparison. Only the external engine's two finger pads changed. The policy's planning physics stayed nominal. The lower setting multiplied a selected coefficient by 0.70. Sliding went from 0.70 to 0.49, torsion from 0.01296 m to 0.009072 m, and rolling friction stayed at 0.0001 m. We used the venue-room profile at the nominal fixture pose, enforced protective stops, modelled the measured gripper reading, and delayed images and joint readings together by one frame. The rehearsal copy forced real mode and matched the wrist calibration to the simulator's camera. Physical pad friction at the venue is unknown.

| Fixture seed | Nominal | Lower torsion | Lower sliding | Both lower |
|---|---:|---:|---:|---:|
| 1 | 77.91, finished | 77.91, finished | 0.06, timed out | 0.00, timed out |
| 0 | 0.00, timed out | 0.00, timed out | 0.00, timed out | 0.00, timed out |

For seed 1 we replayed all four runs with frame-level contact logging. All four repeated their original score, finish flag, precision and step count. On the second pickup, the bolt moved 18.7 mm in the gripper frame over 40 steps at lower sliding friction, versus 0.94 mm over the corresponding 40 steps at nominal friction. In the lower-sliding run the two pads were still touching the bolt at step 510. Both contacts had gone at step 511 and the bolt contacted the table at step 513. The bolt and pads had no measured fixture contact during that airborne loss. The onset was during transport after the initial lift. A separate rerun with the published harness on a device reporting NVIDIA A10G also lost the bolt in flight and timed out. Both pad contacts were gone at step 513 on that rerun. The drop is more reproducible than its exact frame. Tao’s corrected PhysX run seated the bolt on sub-29. The physical pad friction at the venue is still unknown. [Episode outcomes](pad_results.csv) · [Seed 1 traces at 20 Hz](contact_traces.csv.gz) · [Relative bolt motion](seed1-bolt-slip.png)

We then tested four additional fixture starts (seeds 2–5) with nominal versus lower sliding friction. Nominal pads finished 4/4. Lower sliding friction finished 2/4, losing seeds 2 and 3. On seeds 4 and 5, which both versions finished, the lower-friction runs took 1,194 and 896 steps versus 492 and 525 nominally. Across all six tested seeds, the counts were 5/6 and 2/6. This small, paired sample establishes sensitivity under these simulation settings. It does not estimate real-arm success probability.

The trace position is the bolt body's center relative to the midpoint of the two pad geoms, in tool-flange coordinates. The trace contains both pad contacts, bolt contact with other bodies, the bolt axis and the measured pad coefficients for each frame. Each row samples contacts at the end of a control step. Shorter contacts between samples could be missed.

To reproduce, use the pinned rehearsal checkout and contestant pack, plus a fresh test copy of the public policy. The team's Modal runner reads the published weights from its existing evaluation volume. [Rehearsal tools](https://github.com/termvato/DAVE/tree/06d9e1f31bdaa24986d006cc4222ecb71a1e2770/tracks/D_eval/real_gripper)

```sh
export DAVE_REHEARSAL_REPO=/path/to/pinned/DAVE
mkdir -p rehearsal
python "$DAVE_REHEARSAL_REPO/tracks/D_eval/real_gripper/make_test_copy.py" /path/to/public-sub32 rehearsal/forced real
python "$DAVE_REHEARSAL_REPO/tracks/D_eval/real_gripper/make_test_copy.py" rehearsal/forced rehearsal/policy modelcam
export DAVE_SUB32_TEST_COPY="$PWD/rehearsal/policy"
modal run pad_rehearsal.py --seeds 1,0
modal run pad_rehearsal.py --seeds 2,3,4,5 --conditions nominal,slide
DAVE_PAD_TRACE_SCRIPT=pad_contact_trace.py modal run pad_rehearsal.py --seeds 1 --conditions nominal,slide --output pad-edge
```

## Where the pads lost the M16

We recorded every 5 ms physics step during control steps 465–515 of fixture seed 1. Both runs reproduced their earlier score, finish and duration. All 102 end-of-step contact flags per run also matched. During steps 505–511, every loaded pad contact was on the hex head (`part_small_bolt_hit_0`). Both runs already had contact at a pad edge at step 505, when the contact normals were perpendicular to the faces.

| Control step and substep | Lower sliding friction, left / right normal load | Nominal friction, left / right normal load |
|---|---:|---:|
| 510.9 | 37.3 / 37.6 N | 44.0 / 44.1 N |
| 510.10 | 6.6 / 6.7 N | 44.0 / 44.1 N |
| 511.1 | 0 / 0 N | 44.0 / 44.1 N |

At 510.9 the lower-friction run had one loaded contact per pad, 0.44 mm from the left pad edge and 0.08 mm from the right. At 510.10 the remaining left contact normal tilted 52° from the face normal. The nominal run kept two contacts per pad, with normals perpendicular to the faces. The venue finger material remains unconfirmed.

Each row identifies the pad, bolt collider, contact point, normal pointing from pad toward bolt and solved compressive force. Points and normals use the local pad axes. Edge clearance is the signed distance of the projected contact point to the nearest side of the 27 × 65 mm face. A blank collider with zero force records an entire substep without pad–bolt contact. [Paired contact traces](pad_contact_seed1.csv.gz)

We tested a 4 mm horizontal shift toward the head on the same fixture seed. In a rehearsal copy of sub-32, the planner shifted the M16 grasp target along the horizontal projection of the bolt's axis when the absolute vertical component of that unit axis was below 0.22. Grasp height and orientation stayed fixed. The shifted pickup and its control started carrying load on the same physics substep in each friction condition.

At sliding friction 0.49, the shift brought the nearest loaded contacts 1.81 mm and 1.02 mm inside the left and right pads at pickup. Both pads reached zero load at step 508 substep 5, 130 ms earlier than the stock pickup at step 511 substep 1. In the stock trace, geometric contacts persisted for one zero-force sample before clearing. Both runs timed out at 1,200 steps. At nominal friction, stock scored 77.91 in 981 steps and the shifted pickup scored 76.85 in 987 steps. Moving the target 4 mm toward the head alone did not recover this seed. [Four paired outcomes and 200 Hz contact rows](https://discord.com/channels/1576179130481901648/1576179226363568169/1576567968853262508)

## Next hardware evidence

For the M16 pickup, a synchronized wrist and side recording covering closure, lift and the first carry turn would let the team compare shaft motion relative to the fingers against the two physics engines. The gripper opening alone can stay plausible while the bolt slides. For perception, the missing positive control is a known seated M16 seen from the wrist pose the policy actually requests, paired with the same bore empty under the same lighting. Log the requested pose, measured joints, camera frame and image-backed verdict on both. These two measurements address different failure modes.
