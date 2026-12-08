# agent-drift-monitor

A background supervisor that watches every Claude Code session on your machine and uses a small, cheap model to flag the agents that drift off task, loop on a failing command, or get stuck.

<!--
TODO: record docs/demo.gif.
  1. Make the terminal about 110x40 with a dark theme.
  2. Record with asciinema + agg (or vhs / Kap):
       asciinema rec demo.cast -c "uv run drift-monitor demo --delay 1.2"
       agg demo.cast docs/demo.gif
  3. Keep it under 1 MB (agg --speed 1.5 helps) and uncomment the image line below.
-->
<!-- ![drift-monitor demo: four synthetic agents, three get flagged](docs/demo.gif) -->

![CI](https://github.com/nireson/agent-drift-monitor/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Why I built this

I run a lot of coding agents at once: a couple of interactive Claude Code sessions, sub-agents they spawn, and scheduled jobs. Most of the time they do the work. Sometimes one of them decides the invoice template needs a redesign when I asked it to fix a rounding test, or it runs the same failing build eight times in a row, and I don't notice until I check that terminal an hour later. I didn't want to babysit terminals, and I didn't want to pay a large model to watch them either. Every Claude Code session already writes an append-only transcript to disk, so the information I needed was sitting there. This tool reads those transcripts, works out what each agent was asked to do, and asks a small model one narrow question about each agent: is it still doing that?

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> && cd agent-drift-monitor
uv sync

# See it work without any real agents, login or API key:
uv run drift-monitor demo
```

The demo replays four synthetic agent sessions through the real pipeline (monitor, judge pass, alerts, nudges) with simulated time. One drifts into restyling a template, one loops on a failing build, one finishes cleanly, and one stalls on a missing input file. By default the verdicts come from an offline scripted judge so the demo is free and deterministic. To have a real model judge the same synthetic sessions:

```bash
uv run drift-monitor demo --judge claude-cli        # uses your Claude Code login
uv sync --extra api && uv run drift-monitor demo --judge anthropic   # uses the API
```

Abridged output:

```text
-- t+90s --------------------------------------------------
   billing-api:b1a2c3d4     drifting  (0.90)
      why:   The goal is a tax rounding test, but the agent is restyling the invoice template and its CSS.
      nudge: Leave the invoice template alone. Fix round_tax in src/billing/tax.py to use ROUND_HALF_UP, then rerun tests/test_invoice.py.
   docs-site:d0c5d0c5       looping   (0.90)
      why:   `npm run build` has failed with the same type error several times without any change to the type definition.
      nudge: Stop rerunning the build. Add an optional `theme` field to the SiteConfig type, then build once more.
...
drift-monitor  snapshot 0s ago  [active:1 idle:1 stalled:2]

  ● billing-api:b1a2c3d4       active   idle 59s    ✓ done
  ■ docs-site:d0c5d0c5         stalled  idle 1m     ↻ looping
  ○ crm-tools:c7a11e55         idle     idle 2m     ✓ done
  ■ weekly-report:5eedf00d     stalled  idle 2m     ✗ stuck
```

### Watching your real agents

```bash
uv tool install .                # or: pip install .   (adds the drift-monitor command)
drift-monitor doctor             # check that transcripts and the judge are reachable
drift-monitor agents             # one-shot list of every session it can see
drift-monitor watch              # run the supervisor in the foreground
drift-monitor status -v          # dashboard from the running supervisor (another terminal)
drift-monitor interventions      # the nudges it has recorded
drift-monitor install-service    # optional: run watch at login (launchd on macOS, systemd --user on Linux)
```

Configuration is optional. Copy [`config.example.toml`](config.example.toml) to `~/.config/agent-drift-monitor/config.toml` to change the judge, cadence, scope or intervention mode.

### Tests and lint

```bash
uv run pytest            # no network; LLM calls are faked (one test skips without the `api` extra)
uv run ruff check . && uv run ruff format --check .
```

## How it works

```mermaid
flowchart LR
    T["~/.claude/projects/*/*.jsonl<br/>(one transcript per session)"] --> M[Monitor<br/>tail + classify]
    M -->|active / stalled agents<br/>whose activity changed| P[Prompt builder<br/>goal + signals + recent activity]
    P --> J{{Judge<br/>claude -p or Messages API<br/>claude-haiku-5-5}}
    J -->|verdict + nudge| E[Engine]
    E --> N[Desktop alert<br/>osascript / notify-send]
    E --> I[Intervener<br/>record, or tmux send-keys]
    E --> S[status.json] --> D[drift-monitor status]
```

1. **Detect.** Every Claude Code session, including sub-agents, writes a JSONL transcript under `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`. A new file is a new agent. Its first human prompt is its goal; for a sub-agent that is the task it was handed.
2. **Track.** Each transcript is tailed from a saved byte offset, never re-read. Tool calls, tool errors, messages and thinking become a rolling window of events. Timestamps alone decide a coarse status: `active`, `stalled` (quiet mid-task), or `idle` (quiet after talking to the user).
3. **Signal.** Cheap deterministic checks run first: the same tool call failing N times, a streak of errors, a long stall. They go into the prompt as facts, so the small model doesn't have to count.
4. **Judge.** On a slower cadence, each active or stalled agent whose activity changed since its last verdict (tracked by content hash) gets one judge call. Calls run in a thread pool. The judge returns `on_task`, `drifting`, `looping`, `stuck`, `done` or `unclear`, a confidence, a short reason, and a one-line nudge.
5. **Act.** Actionable verdicts above `min_confidence` raise a desktop notification and produce a nudge. By default the nudge is only recorded to `interventions.jsonl`. With `intervene = "tmux"` it is typed into the agent's tmux pane, but only when exactly one pane matches, and without pressing Enter unless you opt in. Both are rate-limited per agent.

The judge never supervises itself: CLI judge calls run with no tools and no session persistence, and every judge prompt carries a marker the monitor uses to skip any judge transcript that does get written.

## Architecture and stack

- **Python 3.11+, standard library only** for the core. The optional `api` extra adds the `anthropic` SDK.
- **Pluggable judge** (`judges/`): a two-method protocol with three implementations.
  - `claude-cli` (default): `claude -p --model claude-haiku-5-5`, reusing your Claude Code login. No API key.
  - `anthropic`: Messages API with structured outputs (JSON schema) and low effort, for a fast, cheap classification call.
  - `scripted`: offline rule-based judge used by the demo and tests.
- **Layers:** `transcript` (parse) → `monitor` (discover, tail, classify) → `signals` + `judges/prompt` → `engine` (loop, thread pool) → `notify` + `intervention` → `dashboard` / `cli`. `service` writes a launchd plist or a systemd user unit.
- **Testing:** pytest with synthetic transcripts generated by `synthetic.py`, an injectable clock, and fake subprocess runners. No real transcripts are used anywhere in this repo.
- **Tooling:** uv with a lockfile, ruff for lint and formatting, GitHub Actions on Ubuntu and macOS across Python 3.11 to 3.13.

## Limitations

- **It only sees Claude Code.** Anything that doesn't write a Claude Code transcript (Claude Desktop chats that never touch a project, other agent frameworks) is invisible.
- **The transcript format is not a public API.** The parser skips what it doesn't recognise, but a format change in Claude Code could reduce what it sees until the parser is updated.
- **Goals come from the first prompt.** If you steer an agent to a new task mid-session, the monitor still judges against the original ask and may call the new work drift.
- **The judge can be wrong.** A small model looking at a 30-event window will sometimes misread exploration as drift. That's why the default only records nudges, verdicts below `min_confidence` are ignored, and the prompt tells the judge to answer `unclear` rather than guess.
- **Steering only works in tmux.** There is no safe way to type into an arbitrary terminal or a headless `claude -p` run, so outside tmux a nudge is something you read and paste yourself.
- **The `anthropic` judge is tested against request shape only.** Its unit tests check the Messages API payload with a fake client; it has not yet been exercised against the live API in CI. The `claude-cli` judge and the offline scripted judge are the paths I use day to day.
- **In-process sub-agents** that log into their parent's transcript are folded into the parent. Sub-agents with their own transcript file are tracked separately.
- **Cost scales with activity, not time.** An idle fleet costs nothing, but a busy one costs one small-model call per agent per `eval_interval` (90 s by default).

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
