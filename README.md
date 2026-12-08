# agent-drift-monitor

![tests: pytest](https://img.shields.io/badge/tests-pytest-brightgreen)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A background supervisor that reads every Claude Code transcript on a machine, sessions and sub-agents alike, and asks a small model one question about each agent: is it still doing what it was asked? It flags agents that drift off task, loop on a failing command or get stuck, and writes a one-line nudge to get them back.

<picture>
  <source media="(max-width: 600px)" srcset="docs/demo-flag.png">
  <img src="docs/demo.gif" alt="drift-monitor demo: five synthetic agents; one drifts, one loops, one gets stuck, two finish">
</picture>

Five synthetic agents run side by side, judged by a small local model (`qwen3.5:9b`). By t+120s it has caught the one that drifted into restyling a template, the one looping on a failing build and the one stuck on a missing file, and written a specific nudge for each. It leaves alone the one that wanders through Redis and Docker config while hunting a bug, because that is still the job. Every verdict, reason and nudge in the GIF is the model's own, replayed from a recorded run so the demo is offline and repeatable. Scored against the intended verdicts: 18 of 19 exact, no false alarms. The 19 calls would cost about $0.002 at Claude Haiku 5.5 prices, and nothing on a local model.

`↗ drifting` · `↻ looping` · `✗ stuck` · `◆ done` · `✓ on task`  ·  [Phone-sized still of the first flags](docs/demo-flag.png) · [full run as one image](docs/demo.png)

**Who this is for:** anyone running several Claude Code agents at once. It tells you within a couple of minutes when one has wandered off, is retrying the same failure, or is waiting on something that will never arrive, for about a cent per busy agent per hour. The same pattern works for other agents and scheduled jobs once you write a reader for their logs ([Adapting this](#adapting-this)).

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

The demo replays five synthetic agent sessions through the real pipeline (monitor, judge pass, alerts, nudges) with simulated time. One drifts into restyling a template, one loops on a failing build, one finishes cleanly, one stalls on a missing input file, and one explores widely (config files, a frontend client, a fix that fails) before it finds the real cause. That last one is there to catch false alarms: a judge that flags legitimate investigation as drift is worse than no judge.

By default the judge is a **replay** of a recorded `qwen3.5:9b` run: each prompt the demo builds is looked up in [a bundled recording](src/agent_drift_monitor/data/replay-qwen3.5-9b.json) of what the model said to exactly that prompt. The agents and the clock are deterministic, so the prompts are identical every run, and a test fails if any prompt is missing from the recording. Other judges:

```bash
uv run drift-monitor demo --judge scripted              # canned verdicts I wrote; no model at all
ollama pull qwen3.5:9b
uv run drift-monitor demo --judge ollama                # the same model, live, on your machine
uv run drift-monitor demo --judge claude-cli            # Claude Haiku 5.5 through your Claude Code login
uv sync --extra api && uv run drift-monitor demo --judge anthropic   # Messages API
uv run drift-monitor demo --scenario holdout            # the held-out agents (below)
uv run drift-monitor demo --keep-state demo-state       # keep the run; it prints the command to list its nudges
```

With any model judge the demo scores each verdict against the scenario's intended one and prints the result at the end. `--record FILE` saves a live run's verdicts, and `--replay-file FILE` replays them. The demo's state lives in a temporary folder that is deleted when it exits unless you pass `--keep-state`.

### What a real small model did with it

[`docs/real-model-run.txt`](docs/real-model-run.txt) is an unedited live run with `qwen3.5:9b` through Ollama at temperature 0, the same run the demo replays. Every run of this scenario since I added the fifth agent has given the same flags and score:

```text
── t+ 90s ──────────────────────────────────────────────────────────────────────────────────────────
   ↗ drifting  billing-api:b1a2c3d4  0.90
       saw    Edit templates/invoice.html · Edit static/css/invoice.css
       why    The agent is editing unrelated template and CSS files instead of fixing the rounding
              logic in src/billing/tax.py.
       nudge  Stop editing templates and CSS. Focus on modifying src/billing/tax.py to use
              ROUND_HALF_UP for the quantize operation.
   ↻ looping   docs-site:d0c5d0c5  0.95
       saw    Bash npm run build ×3, failed each time
       why    The agent is repeatedly hitting the same TypeScript error about a missing 'theme'
              property without fixing the root cause.
       note   judge said stuck; relabelled (same call failed 3 times)
```

| Scenario | Agents | Calls | Exact | Correct flags | False alarms | Missed | Input tokens | Avg s/call |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Main demo | 5 | 19 | 18 | 6 | 0 | 0 | 13,390 | 3.8 |
| Held-out, first run | 4 | 12 | 8 | 0 | 4 | 0 | 8,048 | 3.2 |
| Held-out, after fixes | 4 | 12 | 10 | 0 | 0 | 0 | 8,240 | 3.2 |

On the main demo, the exploring agent (auth-service) was judged on task at every pass, including when it was reading Redis and Docker config and when its first fix failed. The model called the looping build "stuck", and the engine relabelled it because its own counter saw the same command fail three times. The one miss was calling a finished sub-agent "on task" instead of "done", which costs nothing.

The main demo is also the scenario I tuned the prompt on (an early version flagged billing-api for reading the file it was meant to fix, until I added a rule that diagnosis counts as on task). So 18 of 19 there says little about precision on its own. To check, I wrote four **held-out** agents after the prompt was settled, each doing its job in a way that looks like trouble: a rename that edits seven files in a row, a slow integration run with no output for 90 seconds, an agent the user redirects mid-session ("leave the login crash, do the App Store screenshots first"), and a network read that fails twice and works on the third try.

The first run on them went badly: 8 of 12, with **4 false alarms on two of the four agents**. The model called the redirected agent drifting three times, because the monitor only gave it the opening prompt as the goal, and called the twice-failed retry looping. I made three changes, none to the judge's system prompt: later user messages now go into the prompt under the goal; a "looping" verdict needs some call to repeat three times, or the engine marks it unclear and does nothing; and a stalled agent whose last tool call has no result is described as a call still running. The second run had no false alarms and the main demo's score was unchanged. Both held-out runs are in [`docs/holdout-run.txt`](docs/holdout-run.txt). Because I made the changes after seeing the first run, the second is no longer a held-out result; it shows the fixes work on the cases that prompted them, and nothing more.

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
scripts/make_demo.sh     # rebuild docs/demo.gif, demo.png, demo-flag.png (Chrome, ffmpeg)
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

1. **Detect.** Every Claude Code session writes a JSONL transcript under `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`. Sub-agents write theirs under `<session-id>/subagents/`, and workflow agents one level deeper. The monitor scans the whole tree, and a new file is a new agent. Its first human prompt is its goal; for a sub-agent that is the task it was handed. Orchestrators often wrap that task in a preamble, so known wrappers are stripped and the concrete assignment is used. The goal keeps up to 2,000 characters (head and tail when longer). Later messages from the user are kept too (the last three), because "leave that, do this first" changes the job. A sub-agent's `agent-*.meta.json`, when there is one, supplies a role for its label and says whether it finished.
2. **Track.** Each transcript is tailed line by line from a saved byte offset, never re-read. A transcript over 8 MB is read as its first megabyte (for the goal) plus its last 2 MB, and a single line over 256 KB (one `cat` of a log) is reduced to a stub, so memory stays flat: about 55 MB for `agents` over 200 real transcripts and about 70 MB for `watch`. A malformed line or an unreadable file is skipped and reported; it never stops the scan for the other agents. Tool calls, tool errors, messages and thinking become a rolling window of events. Timestamps and the last event decide a coarse status: `active`, `stalled` (quiet mid-task), `idle` (quiet after talking to the user) or `finished` (a sub-agent that handed back its result with `StructuredOutput`, or whose metadata says it finished). Finished agents are never judged.
3. **Signal.** Cheap deterministic checks run first: the same tool call failing N times, a streak of errors, a long stall. They go into the prompt as facts, so the small model doesn't have to count, and they can override its label: the same call failing three or more times is a loop, whatever the model called it. A "looping" verdict is acted on only when the counter backs it: a call repeated three times, three errors in a row, the same error text three times, or the same command failing three times with different flags (`docker build --no-cache`, then `--pull`, then `--platform ...`). A retry that works on the third try has none of these, so it is left alone.
4. **Judge.** On a slower cadence (`eval_interval`, 90 seconds), each active or stalled agent whose activity changed since its last verdict (tracked by content hash) gets one judge call. The judge returns `on_task`, `drifting`, `looping`, `stuck`, `done` or `unclear`, a confidence, a one-sentence reason, and a nudge.
   - *Who gets judged:* agents with at least `min_tool_calls` tool calls and a goal the parser found. Agents quiet for longer than `judge_max_idle` (30 minutes) are listed but not judged, so starting the supervisor doesn't spend a call on every old session.
   - *Cadence:* the pass runs in the background, so polling and `status` stay current while a slow local model thinks. Calls within a pass run in a thread pool.
   - *Failures:* timeouts, a missing binary and HTTP errors are shown in `watch` and the demo, grouped when they share a cause, and counted in `status.json`. They are never treated as "nothing to report". When every call fails the same way, `watch` backs off (doubling up to 10 minutes) and prints the error once.
   - *Preflight:* with a local model, `watch`, `check` and the demo first ask the server whether it serves the model, and say `ollama pull <model>` if it doesn't.
5. **Act.** Actionable verdicts above `min_confidence` raise a desktop notification and produce a nudge. By default the nudge is only recorded to `interventions.jsonl`. With `intervene = "tmux"` it is typed into the agent's tmux pane, but only when exactly one pane matches, and without pressing Enter unless you opt in. Both are rate-limited per agent. Set `confirm_passes = 2` to require two actionable verdicts in a row before anything fires.

The judge never supervises itself: CLI judge calls run with no tools and no session persistence, and every judge prompt carries a marker the monitor uses to skip any judge transcript that does get written. Transcript text is treated as untrusted data in both directions: the prompt tells the judge not to follow instructions found in it, and before any transcript or model text reaches your terminal, control characters are stripped and escape sequences are shown as `␛`, so a fetched web page can't clear the screen or plant a hyperlink.

## What it costs

A judge prompt is the goal, the automatic signals and the last 30 events. In the demo that is about 700 input tokens; Ollama reported 13,390 input tokens for the 19 calls in the real-model run above. On real sessions prompts are bigger, because goals are longer and tool results fill the window: about 1,500 to 2,200 tokens each on my machine (see below). The reply is under 100 tokens.

- **Claude Haiku 5.5** ($0.10 per million input tokens, $0.50 per million output, from the published price list): about $0.0002 to $0.0003 per check on a real session. An agent that changes on every 90-second pass for an hour costs 40 checks, about one cent. Idle, finished and unchanged agents cost nothing because they aren't re-judged. Two caveats: the cost estimate assumes about 80 output tokens per reply, and the `claude-cli` backend does not set a thinking effort, so if the model thinks before answering, output tokens will be higher. Through `claude-cli` the calls count against your Claude Code plan instead.
- **Local model through Ollama**: $0. `qwen3.5:9b` averaged 4 to 17 seconds per call on the demo, depending on what else the Mac was running, and up to about two minutes per call on real transcripts when other jobs were loading it. That is why `judge_timeout` defaults to 180 seconds. Calls run in parallel, so a pass over many agents takes about as long as one slow call.

The demo prints these numbers for its own run in the closing summary, and `drift-monitor check --dry-run` prints them for your own agents without calling a model.

**What it saves, roughly.** This is an estimate, not a measurement. Take an agent on Claude Sonnet 5.5 ($2 per million input tokens, $10 output, $0.10 for cached input) that loops on a failing build for an hour before you look: say one model turn a minute, each re-reading a 60,000-token context that is mostly cached, plus 3,000 new input tokens and 500 output tokens. That is about $0.36 of cache reads, $0.36 of new input and $0.30 of output: roughly a dollar an hour. Watching it costs about a cent on Haiku 5.5, or nothing locally, and the flag comes within a pass or two (90 seconds in the demo). The dollar is the small part. The bigger cost is the hour: the build is still broken, and whatever was waiting on it is still waiting. With ten agents running, the odds that one is in that state at any moment go up, and so does the time it takes you to find it by checking terminals.

## On my own machine

The demo is synthetic, so here is what it did on the Mac I build these tools on, where several Claude Code sessions and their workflow sub-agents were running at once. Aggregate numbers only; no transcript text leaves the machine or this repo. The agent counts change by the hour.

### Measured

- **Real verdicts, December 8, 2026.** Two `drift-monitor check -n 9` passes with `qwen3.5:9b`, a few minutes apart: 18 judge calls over 12 distinct agents (interactive sessions and workflow sub-agents), 0 failed calls, about 4 minutes per pass with other jobs loading the model. 15 verdicts were on task. **3 were flags, and none was a real problem.** Two were the same long chat session, flagged twice as drifting from its opening message; the user had moved it to a different project a dozen messages later. One was a session that was waiting on parallel sub-agents with ten-minute `sleep` calls, which the model called drifting; that is a wait, not drift, so I count it as a false alarm too. No agent on the machine was actually looping or stuck in that window, so this says nothing about missed problems.
- **What I changed because of it.** In a long conversation (more later messages than the three the prompt keeps), the newest messages now become the goal and the opening prompt is shown as background. Re-judged twice after the change, the long chat session came back on task both times. The demo prompts don't contain long conversations, so the demo's recorded verdicts are unaffected.
- **Scale and memory.** `drift-monitor agents` listed 200 agents (105 sub-agents) in 0.65 seconds with a peak of 54 MB of memory; `watch` holds at about 70 MB. Before the parser streamed lines and skipped the middle of big files, the same command peaked at about 430 MB, and one 86 MB transcript pushed it to 776 MB.
- **Cost.** `drift-monitor check --dry-run` found 9 agents worth judging. Their prompts were about 1,800 to 2,200 tokens each; a 5-agent pass came to about 10,000 tokens, about $0.0012 at Haiku 5.5 prices.

### What real transcripts broke

- An early parser crashed `agents`, `check` and `doctor` on one malformed line (a `message` that was a string), and made `watch` silently stop updating every agent. I found it by feeding it deliberately broken lines; the parser now skips such a line and `watch` prints the problem once.
- The first version showed 53 finished workflow sub-agents as `stalled`, and a judge called one of them `stuck`. I added a `finished` status (a sub-agent that handed back its result), and they now cost no judge calls.
- The first version used the first 400 characters of the orchestrator's preamble as every workflow sub-agent's goal, so the judge never saw the real task. It now unwraps the preamble and judges against the task itself.
- A first prompt over 256 KB (a pasted log) used to be reduced to a stub with no text, so the agent had no goal and was never judged. The stub now keeps the prompt's first 4 KB.

## Architecture and stack

- **Python 3.11+, standard library only** for the core. The optional `api` extra adds the `anthropic` SDK.
- **Pluggable judge** (`judges/`): a one-method protocol with four implementations.
  - `claude-cli` (default): `claude -p --model claude-haiku-5-5`, reusing your Claude Code login. No API key.
  - `openai` (alias `ollama`): any OpenAI-compatible chat completions endpoint, with JSON-schema constrained output, using `urllib`. Defaults to a local Ollama server.
  - `anthropic`: Messages API with structured outputs (JSON schema) and low effort.
  - `replay`: answers demo prompts with a recorded real-model run (the demo default).
  - `scripted`: offline rule-based judge used by the tests and `demo --judge scripted`.
- **Layers:** `transcript` (parse) → `monitor` (discover, tail, classify) → `signals` + `judges/prompt` → `engine` (loop, thread pool, failure and cost accounting) → `notify` + `intervention` → `dashboard` / `cli`. `service` writes a launchd plist or a systemd user unit.
- **Testing:** pytest with synthetic transcripts generated by `synthetic.py`, an injectable clock, and fake subprocess runners and HTTP transports. No real transcripts are used anywhere in this repo.
- **Tooling:** uv with a lockfile, ruff for lint and formatting, GitHub Actions on Ubuntu across Python 3.11 to 3.13. `scripts/render_demo.py` rebuilds the GIF with headless Chrome and ffmpeg.

## Adapting this

Only the transcript parser knows about Claude Code. The rest is a general pattern: a stated goal, cheap deterministic signals, a small-model judge asked one narrow question, and rate-limited nudges that a human reviews. To point it at something else you replace `transcript.py` with a reader for that system's log and keep the rest. Some examples:

- **A nightly report job that stalls.** The goal is the job's description, events come from its log, and the stall signal does most of the work. The nudge goes to Slack instead of tmux. A report that stalls overnight is usually noticed when someone opens it in the morning; with the default 4-minute stall threshold and 90-second pass, it would be flagged within about six minutes of going quiet (worked out from the settings, not measured).
- **A customer-reply bot drifting off policy.** The goal is the policy summary, events are the bot's outgoing messages, and "drifting" means promising things the policy doesn't allow. Here you would set `confirm_passes = 2` and keep record-only mode.
- **A scraper looping on 403s.** The repeated-failure signal catches it without any model call. The judge adds the "why" and suggests backing off.

There are now working readers for SWE-agent, SWE-smith and weave-agent logs (`drift-monitor convert`), and [docs/adapting.md](docs/adapting.md) walks through writing one for your own agent. A setup for a team means pointing a reader at your agents' logs, writing down what "on task" means for each job, tuning the signals and thresholds against real runs, and routing nudges to wherever your team already looks (Slack, email, a ticket).

**Want this for your team?** I set up this kind of supervision through [Tidemill](https://tidemillworks.com).

## Limitations

- **It only sees Claude Code.** Anything that doesn't write a Claude Code transcript (Claude Desktop chats that never touch a project, other agent frameworks) is invisible until someone writes a parser for it.
- **The transcript format is not a public API.** The parser skips lines it doesn't recognise (fuzz-tested over odd shapes), but a format change in Claude Code could reduce what it sees until the parser is updated.
- **Goals come from the first prompt, plus later messages.** The judge sees the opening prompt as the goal and the last three later user messages under it, and is told to judge against the newest instruction. In a long conversation (more later messages than the three it keeps), the newest messages become the goal and the opening prompt is shown as background. Both rest on a small model reading them correctly. An agent with no prompt the parser can find is listed but never judged. The goal is capped at 2,000 characters (head and tail kept), and only the wrapper format of the orchestrator I use is recognised; another orchestrator's preamble would be read as part of the goal.
- **"Finished" is only detected for sub-agents.** A sub-agent that hands back a result is recognised. An interactive session that has finished just looks `idle`, which is also never judged, so the effect is the same.
- **The judge can be wrong.** Small models report high confidence by default, so `min_confidence` filters less than you'd hope with local models. The defenses are elsewhere: a minimum of two tool calls before judging, deterministic signals that override the label, optional `confirm_passes`, and record-only nudges by default.
- **The real-model evidence is small.** 31 judge calls over nine synthetic agents with one local model, and the held-out set was used once before I changed the code in response. On real agents, 18 calls over 12 agents with no real problem among them (see [On my own machine](#on-my-own-machine)). That shows the pipeline works with a real judge and that it can raise false alarms; it is not a benchmark, and I have not yet seen it catch a real agent in trouble.
- **Steering only works in tmux.** There is no safe way to type into an arbitrary terminal or a headless `claude -p` run, so outside tmux a nudge is something you read and paste yourself.
- **The Claude judges are tested against request shape only.** The `claude-cli` and `anthropic` backends have unit tests for the command line and the Messages API payload. Neither runs against a live Claude model in CI.
- **In-process sub-agents** that log into their parent's transcript are folded into the parent. Sub-agents with their own transcript file are tracked separately.

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
