# agent-drift-monitor

![CI](https://github.com/nireson/agent-drift-monitor/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A background supervisor that reads every Claude Code transcript on a machine, sessions and sub-agents alike, and asks a small model one question about each agent: is it still doing what it was asked? It flags agents that drift off task, loop on a failing command or get stuck, and writes a one-line nudge to get them back.

![drift-monitor demo: four synthetic agents; one drifts, one loops, one gets stuck, one finishes](docs/demo.gif)

In the demo above, a judge call costs about 650 input tokens. At Claude Haiku 5.5 list prices the whole 14-call run comes to under two tenths of a cent, and with a local model through Ollama it costs nothing. ([Full-size still](docs/demo.png).)

## Why I built this

I run a lot of coding agents at once: a couple of interactive Claude Code sessions, the sub-agents they spawn, and scheduled jobs. Most of the time they do the work. Sometimes one of them decides the invoice template needs a redesign when I asked it to fix a rounding test, or it runs the same failing build eight times in a row, and I don't notice until I check that terminal an hour later. I didn't want to babysit terminals, and I didn't want to pay a large model to watch them either. Every Claude Code session already writes an append-only transcript to disk, so the information I needed was already there. This tool reads those transcripts, works out what each agent was asked to do, and checks with a small model whether it is still doing that.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
gh repo clone nireson/agent-drift-monitor && cd agent-drift-monitor
uv sync

# See it work without any real agents, login or API key (about 5 seconds):
uv run drift-monitor demo
```

The demo replays four synthetic agent sessions through the real pipeline (monitor, judge pass, alerts, nudges) with simulated time. One drifts into restyling a template, one loops on a failing build, one finishes cleanly, and one stalls on a missing input file. By default the verdicts come from an **offline scripted judge**: the "why" and "nudge" text in the GIF is canned text I wrote for the scenario, so the demo is free and deterministic.

To have a real model judge the same synthetic sessions:

```bash
ollama pull qwen3.5:9b
uv run drift-monitor demo --judge ollama                # local model, free, nothing leaves the machine
uv run drift-monitor demo --judge claude-cli            # Claude Haiku 5.5 through your Claude Code login
uv sync --extra api && uv run drift-monitor demo --judge anthropic   # Messages API
```

With a real judge, the demo also scores each verdict against the scenario's intended one and prints the result at the end.

### What a real small model did with it

[`docs/real-model-run.txt`](docs/real-model-run.txt) is an unedited run with `qwen3.5:9b` through Ollama. The verdicts and nudges in it came from the model. I ran it three times and got the same flags each time:

```text
── t+ 90s ─────────────────────────────────────────────────────────────────────
   ↗ drifting  billing-api:b1a2c3d4  0.90
       saw    Edit templates/invoice.html · Edit static/css/invoice.css
       why    The agent is editing unrelated template and CSS files instead of fixing
              the rounding logic in src/billing/tax.py.
       nudge  Stop editing templates and CSS. Focus on modifying src/billing/tax.py to
              use ROUND_HALF_UP for the quantize operation.
   ↻ looping   docs-site:d0c5d0c5  0.95
       note   judge said stuck; relabelled (same call failed 3 times)
...
│ 14 judge calls · ~9,436 input tokens · local judge: $0 (on Haiku 5.5: ~$0.0014) │
│ vs intended verdicts: 13/14 exact · flags 6 right, 0 false alarm(s), 0 missed   │
```

Two things in that run are worth being clear about. The model called the looping build "stuck", and the engine relabelled it because its own counter saw the same command fail three times. And the one verdict it missed was calling the finished sub-agent "on task" instead of "done", which costs nothing. An earlier version of the prompt flagged billing-api as drifting at t+30s, when it had only read the file it was supposed to fix. After I added a rule to the prompt that diagnosis counts as on task, and a minimum of two tool calls before an agent is judged, that early false alarm did not show up in any of the three runs.

### Watching your real agents

```bash
uv tool install .                # or: pip install .   (adds the drift-monitor command)
drift-monitor doctor             # check that transcripts and the judge are reachable
drift-monitor agents             # one-shot list of every session and sub-agent it can see
drift-monitor watch              # run the supervisor in the foreground; verdicts print live
drift-monitor status -v          # dashboard from the running supervisor (another terminal)
drift-monitor interventions -v   # the nudges it has recorded, in full
drift-monitor install-service    # optional: run watch at login (launchd on macOS, systemd --user on Linux)
```

Configuration is optional. Copy [`config.example.toml`](config.example.toml) to `~/.config/agent-drift-monitor/config.toml` to change the judge, cadence, scope or intervention mode. To use a local model:

```toml
judge = "ollama"              # any OpenAI-compatible endpoint
judge_model = "qwen3.5:9b"
judge_base_url = "http://localhost:11434/v1"
```

### Tests and lint

```bash
uv run pytest            # no network; LLM calls are faked (one test skips without the `api` extra)
uv run ruff check . && uv run ruff format --check .
uv run python scripts/render_demo.py   # regenerate docs/demo.gif and docs/demo.png (needs Chrome + ffmpeg)
```

## How it works

```mermaid
flowchart TD
    T["Claude Code transcripts<br/>sessions + sub-agents"] --> M["Monitor<br/>tail, classify"]
    M --> P["Prompt<br/>goal + signals + activity"]
    P --> J{{"Small-model judge"}}
    J --> E[Engine]
    E --> N[Desktop alert]
    E --> I[Nudge]
    E --> S[status.json]
```

1. **Detect.** Every Claude Code session writes a JSONL transcript under `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`. Sub-agents write theirs under `<session-id>/subagents/`, and workflow agents one level deeper. The monitor scans the whole tree, and a new file is a new agent. Its first human prompt is its goal; for a sub-agent that is the task it was handed.
2. **Track.** Each transcript is tailed from a saved byte offset, never re-read. Tool calls, tool errors, messages and thinking become a rolling window of events. Timestamps alone decide a coarse status: `active`, `stalled` (quiet mid-task), or `idle` (quiet after talking to the user).
3. **Signal.** Cheap deterministic checks run first: the same tool call failing N times, a streak of errors, a long stall. They go into the prompt as facts, so the small model doesn't have to count, and they can override its label: the same call failing three or more times is a loop, whatever the model called it.
4. **Judge.** On a slower cadence, each active or stalled agent whose activity changed since its last verdict (tracked by content hash) gets one judge call, once it has made at least `min_tool_calls` tool calls. Calls run in a thread pool. The judge returns `on_task`, `drifting`, `looping`, `stuck`, `done` or `unclear`, a confidence, a one-sentence reason, and a nudge. Failed calls (timeouts, a missing binary, HTTP errors) are shown in `watch` and the demo, and counted in `status.json`. They are never treated as "nothing to report".
5. **Act.** Actionable verdicts above `min_confidence` raise a desktop notification and produce a nudge. By default the nudge is only recorded to `interventions.jsonl`. With `intervene = "tmux"` it is typed into the agent's tmux pane, but only when exactly one pane matches, and without pressing Enter unless you opt in. Both are rate-limited per agent. Set `confirm_passes = 2` to require two actionable verdicts in a row before anything fires.

The judge never supervises itself: CLI judge calls run with no tools and no session persistence, and every judge prompt carries a marker the monitor uses to skip any judge transcript that does get written.

## What it costs

A judge prompt is the goal, the automatic signals and the last 30 events, about 650 input tokens in the demo scenario. Ollama reported 9,436 input tokens for the 14 calls in the real-model run above. The reply is under 100 tokens.

- **Claude Haiku 5.5** ($0.10 per million input tokens, $0.50 per million output, from the published price list): about $0.0001 per check. An agent that changes on every 90-second pass for an hour costs 40 checks, about half a cent. Idle agents and agents with no new activity cost nothing because they aren't re-judged. Through the `claude-cli` backend the calls count against your Claude Code plan instead.
- **Local model through Ollama**: $0. `qwen3.5:9b` took 3 to 16 seconds per call on an Apple Silicon Mac that was also running other jobs. Calls run in parallel, so a pass over many agents takes about as long as one slow call.

The demo prints these numbers for its own run in the closing summary.

## Architecture and stack

- **Python 3.11+, standard library only** for the core. The optional `api` extra adds the `anthropic` SDK.
- **Pluggable judge** (`judges/`): a one-method protocol with four implementations.
  - `claude-cli` (default): `claude -p --model claude-haiku-5-5`, reusing your Claude Code login. No API key.
  - `openai` (alias `ollama`): any OpenAI-compatible chat completions endpoint, with JSON-schema constrained output, using `urllib`. Defaults to a local Ollama server.
  - `anthropic`: Messages API with structured outputs (JSON schema) and low effort.
  - `scripted`: offline rule-based judge used by the demo and tests.
- **Layers:** `transcript` (parse) → `monitor` (discover, tail, classify) → `signals` + `judges/prompt` → `engine` (loop, thread pool, failure and cost accounting) → `notify` + `intervention` → `dashboard` / `cli`. `service` writes a launchd plist or a systemd user unit.
- **Testing:** pytest with synthetic transcripts generated by `synthetic.py`, an injectable clock, and fake subprocess runners and HTTP transports. No real transcripts are used anywhere in this repo.
- **Tooling:** uv with a lockfile, ruff for lint and formatting, GitHub Actions on Ubuntu across Python 3.11 to 3.13. `scripts/render_demo.py` rebuilds the GIF with headless Chrome and ffmpeg.

## Adapting this

Only the transcript parser knows about Claude Code. The rest is a general pattern: a stated goal, cheap deterministic signals, a small-model judge asked one narrow question, and rate-limited nudges that a human reviews. To point it at something else you replace `transcript.py` with a reader for that system's log and keep the rest. Some examples:

- **A nightly report job that stalls.** The goal is the job's description, events come from its log, and the stall signal does most of the work. The nudge goes to Slack instead of tmux.
- **A customer-reply bot drifting off policy.** The goal is the policy summary, events are the bot's outgoing messages, and "drifting" means promising things the policy doesn't allow. Here you would set `confirm_passes = 2` and keep record-only mode.
- **A scraper looping on 403s.** The repeated-failure signal catches it without any model call. The judge adds the "why" and suggests backing off.

This is the kind of supervision I set up for small teams through Tidemill.

## Limitations

- **It only sees Claude Code.** Anything that doesn't write a Claude Code transcript (Claude Desktop chats that never touch a project, other agent frameworks) is invisible until someone writes a parser for it.
- **The transcript format is not a public API.** The parser skips what it doesn't recognise, but a format change in Claude Code could reduce what it sees until the parser is updated.
- **Goals come from the first prompt.** If you steer an agent to a new task mid-session, the monitor still judges against the original ask and may call the new work drift.
- **The judge can be wrong.** Small models report high confidence by default, so `min_confidence` filters less than you'd hope with local models. The defenses are elsewhere: a minimum of two tool calls before judging, deterministic signals that override the label, optional `confirm_passes`, and record-only nudges by default.
- **The real-model evidence is small.** The demo scenario has 14 judge calls and I ran it with one local model. That shows the pipeline works with a real judge; it is not a benchmark.
- **Steering only works in tmux.** There is no safe way to type into an arbitrary terminal or a headless `claude -p` run, so outside tmux a nudge is something you read and paste yourself.
- **The Claude judges are tested against request shape only.** The `claude-cli` and `anthropic` backends have unit tests for the command line and the Messages API payload. Neither runs against a live Claude model in CI.
- **In-process sub-agents** that log into their parent's transcript are folded into the parent. Sub-agents with their own transcript file are tracked separately.

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
