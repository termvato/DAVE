# Real-arm stack: one command on the scrambled package (ione, 29 Nov 08:45)

**Lead / release manager: run this on every package before its gate.** The arm runs our best-scoring submission
unchanged, and a build without these fixes fails the fixture task in the real-arm rehearsal (issues #50, #52, #111).

    python tools/port_realarm_all.py <folder that holds rcpolicy/> --retimer

- It edits the SCRAMBLED package in place (it finds the renamed locals by pattern), so it goes after the scrambler and
  before the gate. It refuses to half-apply: if any anchor is missing it stops and writes nothing.
- Checked on public sub-26 (byte for byte equal to the hand-built, gated stack) and on public sub-27 (applied cleanly;
  0 of 352 calibrated-set pairs differ from sub-27 without `--retimer`).
- `--retimer` adds the simulator retimer on `bolt_to_tray` and task id 2 (gate on sub-27: no finish lost,
  `bolt_to_tray` 111.17 -> 112.28, stand-in-tray look-alikes +1.26). Leave it out for a pure real-arm port.
- `--cue` adds the second real-arm cue (first joint reading), on by default; gated silent in 704 simulator episodes.
- Everything else is real-arm only. The real-arm switch list keeps whatever is in it and gains
  `RCP_RETIME=0+RCP_LAGTOL=2+RCP_REALGRIP=1+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=3+RCP_TRAYDROP=0.02+RCP_REALNUT30=1+RCP_REALCONTRAST=15`.

Check of the result (about 20 minutes, ione runs it on request, issue #52): identity gate against the same package
without the stack; zero `real arm` lines in the simulator logs; the real-cell rehearsal (tray 8 of 8 with stops
enforced, fixture 6 of 8) with the full switch list in every episode log.

The ready-made package of the moment is always the last READY card on issue #52.
