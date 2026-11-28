# Built before the event (before Sat 28 Nov 2026, 12:00)

The event FAQ allows tools built in advance; no private data and no policy trained before the event may go into a
submission. This folder holds that pre-event work:
- **Research** (`research_*.md`, `research_raw_20261127/`): how to train a policy for this task, with sources.
- **Tools**: `/act` server and contract tester, pre-flight and data checks, Modal scripts for training, evaluation
  and timing, an Isaac Lab stand-in scene (`isaac_standin/`) used to rehearse the pipeline.
- **Rehearsal results** (`briefing_20261128.md`, `RUN_LOG.md`, `test_results/`): timing and pipeline tests on
  public datasets (LIBERO, a public UR12e dataset) and on our own synthetic stand-in data.

No trained weights are in this repo. Every rehearsal checkpoint was deleted, locally and on Modal. Every policy we
submit is trained and built during the event, on event data.

Run scripts from this folder (`cd pre_event`); `.venv` here is a link to the repo's environment.
