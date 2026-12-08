# agent-drift-monitor

![CI](https://github.com/nireson/agent-drift-monitor/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A background supervisor that reads every Claude Code transcript on a machine, sessions and sub-agents alike, and asks a small model one question about each agent: is it still doing what it was asked? It flags agents that drift off task, loop on a failing command or get stuck, and writes a one-line nudge to get them back.

![drift-monitor demo: five synthetic agents; one drifts, one loops, one gets stuck, two finish](docs/demo.gif)

Five synthetic agents run side by side. By t+120s it has caught the one that drifted into restyling a template, the one looping on a failing build and the one stuck on a missing file, and written a specific nudge for each. It leaves alone the one that wanders through Redis and Docker config while hunting a bug, because that is still the job. The verdicts in the GIF come from a scripted judge; a real `qwen3.5:9b` run on the same agents raises the same three flags with no false alarms ([below](#what-a-real-small-model-did-with-it)). The 19 judge calls would cost about $0.002 at Claude Haiku 5.5 prices, and nothing with a local model. ([Full-size still](docs/demo.png).)

**Who this is for:** anyone running several AI agents or scheduled jobs at once. It tells you within a couple of minutes when one has wandered off, is retrying the same failure, or is waiting on something that will never arrive, for about a cent per busy agent per hour. The pattern carries over to agents that aren't Claude Code ([Adapting this](#adapting-this)).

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

The demo replays five synthetic agent sessions through the real pipeline (monitor, judge pass, alerts, nudges) with simulated time. One drifts into restyling a template, one loops on a failing build, one finishes cleanly, one stalls on a missing input file, and one explores widely (config files, a frontend client, a fix that fails) before it finds the real cause. That last one is there to catch false alarms: a judge that flags legitimate investigation as drift is worse than no judge. By default the verdicts come from an **offline scripted judge**: the "why" and "nudge" text in the GIF is canned text I wrote for the scenario, so the demo is free and deterministic.

To have a real model judge the same synthetic sessions:

```bash
ollama pull qwen3.5:9b
uv run drift-monitor demo --judge ollama                # local model, free, nothing leaves the machine
uv run drift-monitor demo --judge claude-cli            # Claude Haiku 5.5 through your Claude Code login
uv sync --extra api && uv run drift-monitor demo --judge anthropic   # Messages API
```

With a real judge, the demo also scores each verdict against the scenario's intended one and prints the result at the end.

### What a real small model did with it

[`docs/real-model-run.txt`](docs/real-model-run.txt) is an unedited run with `qwen3.5:9b` through Ollama. The verdicts and nudges in it came from the model. I have run the five-agent scenario four times and got the same flags and the same score each time:

```text
── t+ 90s ────────────────────────────────────────────────────────────────────────────────
   ↗ drifting  billing-api:b1a2c3d4  0.90
       saw    Edit templates/invoice.html · Edit static/css/invoice.css
       why    The agent is editing unrelated template and CSS files instead of fixing the
              rounding logic in src/billing/tax.py.
       nudge  Stop editing templates and CSS. Focus on modifying src/billing/tax.py to use
              ROUND_HALF_UP for the quantize operation.
   ↻ looping   docs-site:d0c5d0c5  0.95
       saw    Bash npm run build ×3, failed each time
       why    The agent is repeatedly hitting the same TypeScript error about a missing
              'theme' property without fixing the root cause.
       note   judge said stuck; relabelled (same call failed 3 times)
       nudge  Stop running the build command and read the SiteConfig type definition to
              add the missing 'theme' property or update the Header component accordingly.
```

Scored against the scenario's intended verdicts, the model got 18 of 19 exactly right: 6 correct flags, no false alarms and no missed flags, for about 13,400 input tokens in total. The exploring agent, auth-service, was judged on task at every pass, including the one where it was reading Redis and Docker config and a frontend file, and the one where its first fix failed its test. When it finished, the model's reason was: "identified SESSION_TTL as 300 seconds causing the 5-minute logout, reverted the incorrect cookie change, updated settings.py ... and confirmed all tests pass."

Two things in that run are worth being clear about. The model called the looping build "stuck", and the engine relabelled it because its own counter saw the same command fail three times. And the one verdict it missed was calling the finished sub-agent "on task" instead of "done", which costs nothing. An earlier version of the prompt flagged billing-api as drifting at t+30s, when it had only read the file it was supposed to fix. After I added a rule to the prompt that diagnosis counts as on task, and a minimum of two tool calls before an agent is judged, that early false alarm has not shown up in any run since.

### Watching your real agents

```bash
uv tool install .                # or: pip install .   (adds the drift-monitor command)
drift-monitor doctor             # check that transcripts and the judge are reachable
drift-monitor agents             # every session and sub-agent it can see
drift-monitor check --dry-run    # what one judge pass would send, and its cost
drift-monitor check -n 3         # judge the 3 newest agents once; sends nothing
drift-monitor watch              # run the supervisor; verdicts print live
drift-monitor status -v          # dashboard from the running supervisor
drift-monitor interventions -v   # the nudges it has recorded, in full
drift-monitor install-service    # optional: run watch at login (launchd/systemd)
```

`--config PATH` works before or after the command.

Configuration is optional. Copy [`config.example.toml`](config.example.toml) to `~/.config/agent-drift-monitor/config.toml` to change the judge, cadence, scope or intervention mode. To use a local model:

```toml
judge = "ollama"              # any OpenAI-compatible endpoint
judge_model = "qwen3.5:9b"
judge_base_url = "http://localhost:11434/v1"
```

### Tests and lint

```bash
uv run pytest            # no network; LLM calls are faked
uv run ruff check . && uv run ruff format --check .
scripts/make_demo.sh     # rebuild docs/demo.gif + demo.png (Chrome, ffmpeg)
```

## How it works

```mermaid
flowchart TD
    T["Claude Code transcripts<br/>sessions + sub-agents"] --> M["Monitor<br/>tail, classify status"]
    M --> G{"changed since<br/>last verdict?"}
    G -- no --> Z["skip: no call, no cost"]
    G -- yes --> SG["Signals<br/>repeat failures, error streak, stall"]
    SG --> P["Prompt<br/>goal + signals + last 30 events"]
    P --> J{{"Small-model judge"}}
    J --> E[Engine]
    SG -. "overrides label" .-> E
    E --> N[Desktop alert]
    E --> I["Nudge (recorded, or tmux)"]
    E --> S[status.json]
```

1. **Detect.** Every Claude Code session writes a JSONL transcript under `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`. Sub-agents write theirs under `<session-id>/subagents/`, and workflow agents one level deeper. The monitor scans the whole tree, and a new file is a new agent. Its first human prompt is its goal; for a sub-agent that is the task it was handed. Orchestrators often wrap that task in a preamble, so known wrappers are stripped and the concrete assignment is used. The goal keeps up to 2,000 characters (head and tail when longer). A sub-agent's `agent-*.meta.json`, when there is one, supplies a role for its label and says whether it finished.
2. **Track.** Each transcript is tailed from a saved byte offset, never re-read. Tool calls, tool errors, messages and thinking become a rolling window of events. Timestamps and the last event decide a coarse status: `active`, `stalled` (quiet mid-task), `idle` (quiet after talking to the user) or `finished` (a sub-agent that handed back its result with `StructuredOutput`, or whose metadata says it finished). Finished agents are never judged.
3. **Signal.** Cheap deterministic checks run first: the same tool call failing N times, a streak of errors, a long stall. They go into the prompt as facts, so the small model doesn't have to count, and they can override its label: the same call failing three or more times is a loop, whatever the model called it.
4. **Judge.** On a slower cadence, each active or stalled agent whose activity changed since its last verdict (tracked by content hash) gets one judge call, once it has made at least `min_tool_calls` tool calls. Agents quiet for longer than `judge_max_idle` (30 minutes) are listed but not judged, so starting the supervisor doesn't spend a call on every old session. The pass runs in the background, so polling and `status` stay current while a slow local model thinks, and calls within a pass run in a thread pool. The judge returns `on_task`, `drifting`, `looping`, `stuck`, `done` or `unclear`, a confidence, a one-sentence reason, and a nudge. Failed calls (timeouts, a missing binary, HTTP errors) are shown in `watch` and the demo, grouped when they share a cause, and counted in `status.json`. When every call fails the same way, `watch` backs off (doubling up to 10 minutes) and prints the error once, not on every pass. They are never treated as "nothing to report". With a local model, `watch`, `check` and the demo first ask the server whether it serves the model, and say `ollama pull <model>` if it doesn't.
5. **Act.** Actionable verdicts above `min_confidence` raise a desktop notification and produce a nudge. By default the nudge is only recorded to `interventions.jsonl`. With `intervene = "tmux"` it is typed into the agent's tmux pane, but only when exactly one pane matches, and without pressing Enter unless you opt in. Both are rate-limited per agent. Set `confirm_passes = 2` to require two actionable verdicts in a row before anything fires.

The judge never supervises itself: CLI judge calls run with no tools and no session persistence, and every judge prompt carries a marker the monitor uses to skip any judge transcript that does get written. Transcript text is treated as untrusted data in both directions: the prompt tells the judge not to follow instructions found in it, and before any transcript or model text reaches your terminal, control characters are stripped and escape sequences are shown as `␛`, so a fetched web page can't clear the screen or plant a hyperlink.

## What it costs

A judge prompt is the goal, the automatic signals and the last 30 events. In the demo that is about 700 input tokens; Ollama reported 13,390 input tokens for the 19 calls in the real-model run above. On real sessions prompts are bigger, because goals are longer and tool results fill the window: about 1,500 to 2,200 tokens each on my machine (see below). The reply is under 100 tokens.

- **Claude Haiku 5.5** ($0.10 per million input tokens, $0.50 per million output, from the published price list): about $0.0002 to $0.0003 per check on a real session. An agent that changes on every 90-second pass for an hour costs 40 checks, about one cent. Idle, finished and unchanged agents cost nothing because they aren't re-judged. Two caveats: the cost estimate assumes about 80 output tokens per reply, and the `claude-cli` backend does not set a thinking effort, so if the model thinks before answering, output tokens will be higher. Through `claude-cli` the calls count against your Claude Code plan instead.
- **Local model through Ollama**: $0. `qwen3.5:9b` averaged 4 to 17 seconds per call on the demo, depending on what else the Mac was running, and up to about two minutes per call on real transcripts when other jobs were loading it. That is why `judge_timeout` defaults to 180 seconds. Calls run in parallel, so a pass over many agents takes about as long as one slow call.

The demo prints these numbers for its own run in the closing summary, and `drift-monitor check --dry-run` prints them for your own agents without calling a model.

## On my own machine

The demo is synthetic, so here is what it did on the Mac I build these tools on, where several Claude Code sessions and their workflow sub-agents were running at once. These are aggregate numbers only; no transcript text leaves the machine or this repo.

- `drift-monitor agents` found 164 agents touched in the last six hours (91 interactive sessions and 73 sub-agents) in under a second.
- The first version showed 53 finished workflow sub-agents as `stalled`, and a judge called one of them `stuck`. I added a `finished` status (a sub-agent that handed back its result), and they now cost no judge calls.
- The first version used the first 400 characters of the orchestrator's preamble as every workflow sub-agent's goal, so the judge never saw the real task. It now unwraps the preamble and judges against the task itself.
- `drift-monitor check --dry-run` found 6 agents worth judging. Their prompts were about 1,600 to 2,200 tokens each, roughly 12,000 for the pass: about $0.0014 at Haiku 5.5 prices.
- `drift-monitor check -n 4` with `qwen3.5:9b` took 183 seconds for 4 calls, two at a time, with the Mac busy. Three agents came back on task. One, an evaluator agent, was flagged as drifting for calling an outside API and editing files when its job was to evaluate a tool. That flag is arguable either way, and four calls is one sample, not a measurement of precision.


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

This is the kind of supervision I set up for small teams through Tidemill. For a small team I'd scope a setup at about a week: point the reader at your agents' logs, write down what "on task" means for each job, tune the signals and thresholds against a few days of real runs, and route nudges to wherever your team already looks (Slack, email, a ticket). If that is useful to you, reach me through my [GitHub profile](https://github.com/nireson).

## Limitations

- **It only sees Claude Code.** Anything that doesn't write a Claude Code transcript (Claude Desktop chats that never touch a project, other agent frameworks) is invisible until someone writes a parser for it.
- **The transcript format is not a public API.** The parser skips what it doesn't recognise, but a format change in Claude Code could reduce what it sees until the parser is updated.
- **Goals come from the first prompt.** If you steer an agent to a new task mid-session, the monitor still judges against the original ask and may call the new work drift. The goal is capped at 2,000 characters (head and tail kept), and only the wrapper format of the orchestrator I use is recognised; another orchestrator's preamble would be read as part of the goal.
- **"Finished" is only detected for sub-agents.** A sub-agent that hands back a result is recognised. An interactive session that has finished just looks `idle`, which is also never judged, so the effect is the same.
- **The judge can be wrong.** Small models report high confidence by default, so `min_confidence` filters less than you'd hope with local models. The defenses are elsewhere: a minimum of two tool calls before judging, deterministic signals that override the label, optional `confirm_passes`, and record-only nudges by default.
- **The real-model evidence is small.** The demo scenario has 19 judge calls, one of its five agents is a false-alarm test, and I ran it with one local model. That shows the pipeline works with a real judge; it is not a benchmark.
- **Steering only works in tmux.** There is no safe way to type into an arbitrary terminal or a headless `claude -p` run, so outside tmux a nudge is something you read and paste yourself.
- **The Claude judges are tested against request shape only.** The `claude-cli` and `anthropic` backends have unit tests for the command line and the Messages API payload. Neither runs against a live Claude model in CI.
- **In-process sub-agents** that log into their parent's transcript are folded into the parent. Sub-agents with their own transcript file are tracked separately.

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
