# How it works

```mermaid
flowchart TD
    T["Claude Code transcripts<br/>sessions + sub-agents<br/>(or converted logs from other agents)"] --> M["Monitor<br/>tail, classify status"]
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

1. **Detect.** Every Claude Code session writes a JSONL transcript under
   `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`. Sub-agents write
   theirs under `<session-id>/subagents/`, and workflow agents one level
   deeper. The monitor scans the whole tree, and a new file is a new agent.
   Its first human prompt is its goal; for a sub-agent that is the task it was
   handed. Known orchestrator wrappers are stripped so the concrete assignment
   is used. The goal keeps up to 2,000 characters (head and tail when longer).
   The last three later user messages are kept too, because "leave that, do
   this first" changes the job. In a long conversation the newest messages
   become the goal and the opening prompt is shown as background.
2. **Track.** Each transcript is tailed line by line from a saved byte offset,
   never re-read. A transcript over 8 MB is read as its first megabyte (for the
   goal) plus its last 2 MB, and a single line over 256 KB is reduced to a stub,
   so memory stays flat. A malformed line or an unreadable file is skipped and
   reported; it never stops the scan. Timestamps and the last event decide a
   coarse status: `active`, `stalled` (quiet mid-task), `idle` (quiet after
   talking to the user) or `finished` (a sub-agent that handed back its
   result). Finished and idle agents are never judged.
3. **Signal.** Cheap deterministic checks run first: the same tool call
   failing N times, a streak of errors, the same command failing with
   different flags, a long stall. They go into the prompt as facts, so the
   small model doesn't have to count. They also override its label: the same
   call failing three or more times is a loop, whatever the model called it.
   A "looping" verdict is acted on only when a counter backs it; otherwise the
   engine marks it unclear and does nothing.
4. **Judge.** Every `eval_interval` (90 s), each active or stalled agent whose
   activity changed since its last verdict gets one judge call. The judge
   returns `on_task`, `drifting`, `looping`, `stuck`, `done` or `unclear`, a
   confidence, a one-sentence reason and a nudge. Agents with fewer than
   `min_tool_calls` calls, or quiet for longer than `judge_max_idle` (30
   minutes), are listed but not judged. Calls run in a background thread
   pool. Failures (timeouts, HTTP errors, a missing binary) are shown and
   counted, never treated as "nothing to report", and `watch` backs off when
   every call fails the same way.
5. **Act.** Actionable verdicts above `min_confidence` raise a desktop
   notification and produce a nudge. By default the nudge is only recorded to
   `interventions.jsonl`. With `intervene = "tmux"` it is typed into the
   agent's tmux pane, but only when exactly one pane matches, and without
   pressing Enter unless you opt in. Both are rate-limited per agent.
   `confirm_passes = 2` requires two actionable verdicts in a row.

**Safety.** The judge never supervises itself: CLI judge calls run with no
tools and no session persistence, and every judge prompt carries a marker the
monitor uses to skip any judge transcript that gets written. Transcript text
is treated as untrusted in both directions: the prompt tells the judge not to
follow instructions found in it, and control characters and escape sequences
are neutralised before any transcript or model text reaches your terminal.

Thresholds, cost and rollout are in [operations.md](operations.md).

## Other agents

Only `transcript.py` knows about Claude Code. Readers in
`src/agent_drift_monitor/readers/` (SWE-agent, SWE-smith, weave-agent) turn
other agents' logs into Claude Code transcripts with
`drift-monitor convert`, and the rest of the pipeline runs unchanged. This is
batch conversion of finished logs; live watching of a non-Claude agent needs
the reader to run as the log is written. See [adapting.md](adapting.md).

## Architecture and stack

- **Python 3.11+, standard library only** for the core. The optional `api`
  extra adds the `anthropic` SDK.
- **Pluggable judge** (`judges/`), a one-method protocol:
  - `claude-cli` (default for `watch`): `claude -p --model claude-haiku-5-5`,
    reusing your Claude Code login. No API key.
  - `openai` (alias `ollama`): any OpenAI-compatible endpoint with
    JSON-schema constrained output. Defaults to a local Ollama server.
  - `anthropic`: Messages API with structured outputs. Credentials come from the
    SDK's own chain: `ANTHROPIC_API_KEY`, or a login from `ant auth login`; with
    neither, the judge says so. `judge_api_key_env` names another variable to use.
  - `replay`: answers prompts from a recorded real-model run (the default for
    `demo` and `eval`).
  - `scripted`: offline rule-based judge for tests and `demo --judge scripted`.
- **Layers:** `transcript` (parse) → `monitor` (discover, tail, classify) →
  `signals` + `judges/prompt` → `engine` (loop, thread pool, failure and cost
  accounting) → `notify` + `intervention` → `dashboard` / `cli`. `readers/`
  convert other formats; `realeval` scores the real-trajectory set; `service`
  writes a launchd plist or a systemd user unit.
- **Testing:** pytest with synthetic transcripts from `synthetic.py`, three
  short real slices in `tests/fixtures/real/`, an injectable clock, and fake
  subprocess runners and HTTP transports. No network. The `claude-cli` and
  `anthropic` judges are tested against request shape only.
- **Tooling:** uv with a lockfile, ruff, GitHub Actions on Ubuntu across
  Python 3.11 to 3.13. CI also runs the demo and the real-trajectory replay.
  `scripts/make_demo.sh` rebuilds the media with headless Chrome and ffmpeg.

## Notes from my own machine (not logged)

Before the public-trajectory evaluation, I ran the monitor on the Claude Code
agents on my own Mac. Those transcripts are private, so there is **no
committed log** for anything in this section. Treat it as an engineering
note, not evidence. The reproducible results are in
[real-trajectories.md](real-trajectories.md).

- Two `drift-monitor check -n 9` passes with qwen3.5:9b gave 18 verdicts over
  12 agents: 15 on task and 3 flags, all false alarms (a long chat the user
  had redirected, twice, and a session waiting on sub-agents with `sleep`).
  No agent was actually in trouble in that window. The redirected-chat case
  is why the newest messages now become the goal in long conversations.
- `drift-monitor agents` listed 200 agents in under a second at about 54 MB
  peak memory. Before the parser streamed lines and skipped the middle of
  big files it peaked at about 430 MB. You can measure your own with
  `/usr/bin/time -l drift-monitor agents` (macOS) or `/usr/bin/time -v` (Linux).

What those real transcripts broke, and what changed:

- One malformed line (a `message` that was a string) crashed `agents`,
  `check` and `doctor`, and silently stopped `watch`. The parser now skips
  such a line and `watch` reports it once.
- Finished workflow sub-agents showed as `stalled`, and a judge called one
  `stuck`. There is now a `finished` status, and those agents cost no calls.
- Every workflow sub-agent's goal was the orchestrator's preamble. The
  preamble is now unwrapped and the real task is judged.
- A first prompt over 256 KB (a pasted log) became a stub with no text, so
  the agent was never judged. The stub now keeps the first 4 KB.
