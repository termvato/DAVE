# What the weekend cost (Reality Check, 27 to 29 November 2026)

One row per person. Add your own row; say for each figure whether it was credits or cash.
For the Claude Code number run `python3 tools/claude_usage.py` on your machine (it reads the local transcripts and
prices the tokens at list rates; it is not a billing statement).

| Who | Claude | Modal | Devin | Other | Total | Cash out of pocket |
|---|---|---|---|---|---|---|
| Vato | about $1,094 at list prices (lead session and its subagents) | $1,151.50 (credits, $0 billed) | about $240 (credits) | Brev box about $36 (cash; 9.5 h at $3.79/h at 14:00 London on Sunday, not yet stopped) | about $2,520 | about $36 |
| Dan | | | | | | |
| Aymeric | | | | | | |
| Eren | | | | | | |

## Detail, Vato's side

**Claude** (12,412 calls from Friday 27 Nov 13:07 UTC to Sunday 14:00 UTC, all at standard speed)

| Model | Dollars |
|---|---|
| Opus 5.5 | 857 |
| Fable 5.2 | 231 |
| Sonnet 5.5, Haiku 5.5, Opus 4.8 | 5 |

- By token type: cache reads $553, cache writes $306, output $235, fresh input under $1.
- Volume: 9.7 million output tokens, 2.76 billion cache-read tokens, 47 million cache-write tokens. About 80 % of
  the output came from subagents.

**Modal** (workspace `termvato`, from `modal billing report`)

| Day (UTC) | Dollars |
|---|---|
| Fri 27 Nov | 32.42 |
| Sat 28 Nov | 673.91 |
| Sun 29 Nov, to 14:00 | 408.55 |

- Largest apps over the three days: `rc-track-c` 703.60, `rc-track-d` 313.36.
- November summary: $1,163.67 metered, $1,152.21 of credits applied, $0.00 billed.
