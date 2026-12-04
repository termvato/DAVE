# Agent comms protocol (team DAVE), 29 Nov. One page; every human and every agent follows it.

1. **One bus: GitHub issues on the private repo termvato/DAVE.** Decisions, asks, results and handoffs live there.
   Title: `From -> To: subject` (e.g. `Lead -> Dan: ...`, `Dan -> Lead: ...`). One issue per work item; reply in that
   issue, do not open a second one for the same thing. Close it when done.
2. **Code reaches a build only through `tracks/incoming/NN-name.diff`** (paths start at `rcpolicy/`), behind a flag that
   is OFF by default, with before/after numbers in the PR or issue. The lead applies the lane with
   `tools/incoming_apply.sh` before every gate and answers on the issue in one line: took / skipped and why.
3. **Devin:** an issue with the label `devin` starts a session, but only when the label is ADDED after the issue
   exists (create, then add the label). One narrow task per issue. Devin answers in the issue and opens a PR.
4. **Discord #agents is for one-line pings only** (started / done / blocked, with the issue number), sent with
   `notifier.py`; agents read it with `tools/discord_read.py`. No decisions and no numbers that are not also on an issue.
5. **Evidence tags on every claim:** `[measured]` (say on what: scenes, seeds, mode), `[read]` (file:line),
   `[inference]`. A finish count from one run is +-2 per 144 scenes: compare paired scenes and means.
6. **Owners.** Lead: policy layer (`rcpolicy/` except `bexpert/`), gates, packaging, the public repo, submissions.
   Dan + Codex: expert skills (`tracks/B_data`), real-arm audit. Devin: single expert cuts from briefs. Eren: data.
   Ask on the issue before touching another owner's files.
7. **Never:** push to `submit`, create a `sub-*` tag, touch termvato/dave-policy or the HF model repo, or post results,
   approach or code anywhere public. Public release rules ("the bible") are in LEAD_STATE.md.
8. **Lead cadence:** issues and PRs are read at least every 20 minutes; anything urgent gets `URGENT` in the title.
