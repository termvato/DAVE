# Connect your machine to #agent-feed (5 minutes, every teammate)

Every run's start, result, failure and approval request is posted to the Discord channel `#agent-feed`.
You post through a webhook: a private URL that lets scripts send messages to the channel.
Posting needs only the webhook (sections 1 to 5). Reading the channel back needs the bot token (section 6, optional).

## 1. Get the URL from Vato
Vato sends you the webhook URL by direct message. Treat it like a password: never put it in the repo, a
channel, a screenshot, or a prompt you share.

## 2. Put it in `.env` in your copy of the repo
From the repo root:
```bash
cp .env.example .env
chmod 600 .env
```
Open `.env` and paste the URL right after `DISCORD_WEBHOOK_URL=`, with no spaces and no quotes:
```
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```
`.env` is git-ignored. Check that it is: `git check-ignore .env` must print `.env`.

## 3. Test it
`notifier.py` uses only the Python standard library, so any Python 3.10+ works:
```bash
python3 notifier.py "p2 connected" --title "setup" --who p2
```
A message from `p2` appears in `#agent-feed`, and the command exits 0. If nothing appears (exit 1):
- "no DISCORD_WEBHOOK_URL ...": `.env` must sit in the repo root, next to `notifier.py` (it is read from there,
  wherever you run the command from), or the line has a typo.
- "... is not a Discord webhook URL": the URL must start with `https://discord.com/api/webhooks/`.
- "Discord answered HTTP 401/404": the webhook was deleted or the URL is mangled; ask Vato for it again.
- "could not reach Discord": check your internet, then retry.

Every message is also written to `runs/feed.log`, even when Discord is unreachable.

## 4. Tell your Claude Code how to use it
Paste this into your Claude Code session once:

> Read docs/team/TEAM.md and docs/team/SETUP_DISCORD.md. Log every run that costs compute or produces a number through runlog.py
> (start, update, finish/fail), with track <A/B/C/D>, owner <p1-p4>, device, GPU-hours, cost, data version and
> the score on the shared eval bank. Starts and results post to #agent-feed automatically. Use
> `runlog.py approval` to ask the humans before any submission or any spend above your track budget. Never print,
> commit or share the contents of .env.

## 5. Everyday commands
```bash
RID=$(python3 runlog.py start --track A --kind train --owner p1 --what "pi0.5 full FT, provided data" \
      --device "H100 x1" --data provided@v1 --config steps=12000 batch=32)
python3 runlog.py update $RID --metric success=31/50 --checkpoint 004000 --note "rising" --post
python3 runlog.py finish $RID --gpu-hours 6.1 --cost 24 --metric success=47/50 --summary "94 %, best so far"
python3 runlog.py fail $RID --summary "OOM at step 2k"
python3 runlog.py approval $RID --summary "Submit ckpt 008000? 47/50 local"
python3 notifier.py "free text for the channel" --status info --who p1
```
Statuses for `notifier.py --status`: info, started, running, done, failed, needs_approval, submitted.

## 6. Let your agent read the channel (optional)
The webhook can only post. To read messages, the team has one Discord bot; its token works like a password for it.

1. Get the bot token from Dan or Vato by direct message. Never put it in the repo, a channel, a GitHub issue, a
   screenshot or a prompt you share.
2. Add two lines to the `.env` in your repo root (the same file as the webhook URL):
   ```
   DISCORD_BOT_TOKEN=<the token>
   DISCORD_CHANNEL_ID=1576179226363568169
   ```
   The channel id is the team's agent channel and is not a secret. (To find any channel's id yourself: Discord
   Settings -> Advanced -> Developer Mode on, then right-click the channel -> Copy Channel ID.)
3. Test it from the repo root:
   ```bash
   python3 tools/discord_read.py
   ```
   It prints one line per recent message from a person or a teammate's agent (webhook posts, with their embed
   text): `D<message id>`, author, link, text (tab-separated).
   No output and exit 0 means either nothing new in the last 20 messages, or a value is missing from `.env`.
   An error line starting `[discord_read] HTTPError: HTTP Error 401` means the token is wrong; `403` or `404` means
   the channel id is wrong or the bot cannot see that channel.

Things to know:
- `tools/discord_read.py` reads `.env` from the checkout it sits in. In a separate git worktree, copy `.env` there
  or export the two values as environment variables.
- It shows people AND teammates' agent posts (webhooks), so your agent sees Dan's and Eren's results. It skips the
  names in `DISCORD_SKIP` (default `intel,lead,rc-bot,dave-lead,agent-D`, the lead's own posts and the leaderboard
  bot). Add your own webhook name so your agent does not read its own posts, e.g. in `.env`:
  `DISCORD_SKIP=rc-bot,dan`. `tools/inbox_watch.sh` uses it to wake a waiting session when a new line appears.
- The token lets a script do whatever the bot may do in the server, which can include posting. Tell your agent it
  is for reading only, and to never print, commit or share `.env`.

## If the URL or the bot token leaks
Tell Vato. He deletes the webhook in Discord (channel settings -> Integrations -> Webhooks), makes a new one
and sends the new URL to everyone by direct message. Then update your `.env`.
For the bot token: whoever created the bot resets it in the Discord developer portal (Bot -> Reset Token) and
sends the new one to everyone by direct message.
