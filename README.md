# agent-drift-monitor

![tests: pytest](https://img.shields.io/badge/tests-pytest-brightgreen)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A background supervisor that reads coding-agent transcripts and asks a small, cheap model one question about each agent: is it still doing what it was asked? It flags agents that drift, loop or get stuck, and writes a one-line nudge to get them back.

<p align="center">
  <img src="docs/report-desktop.png" alt="HTML run report: a Llama 3.1 SWE-agent run flagged as looping at step 7" width="62%">
  <img src="docs/report-phone.png" alt="The same report on a phone" width="26%">
</p>

<img src="docs/term-report.png" alt="Terminal: drift-monitor report on the same run" width="100%">

`drift-monitor report <run> --html out.html` writes a static page like the one above for any run. **Live demo: [run reports](https://nireson.github.io/agent-drift-monitor/demo/)**. All shots are real output on the public trajectories below, replaying recorded **claude-haiku-5-5** verdicts from 2026-12-09.

<picture>
  <source media="(max-width: 600px)" srcset="docs/real-loop.png">
  <img src="docs/real-demo.gif" alt="drift-monitor on real public runs: a loop flagged at call 7 of 398, a resolved run left alone, a stall, and the Claude and qwen3.5:9b scores side by side">
</picture>

Data: nebius SWE-agent (CC-BY-4.0, Built with Llama), SWE-smith (MIT), weave-agent (CC0); see [SOURCES.md](SOURCES.md). Reasons and nudges are model output; SWE runs have no timestamps, so their clock is synthetic.

**Real-data result:** on 23 public agent runs, Claude Haiku 5.5 flagged **all 11 loops** (9 first called "looping") and **both stalls**, and raised **0 false alarms on 10 resolved runs**. The four long loops were caught at tool call 7 to 18 of runs that went on for 260 to 398 calls. The whole run cost **$0.031**. [Log](evals/real/run-live-claude-haiku-5-5.txt) · [per-call token usage](evals/real/usage-claude-haiku-5-5.jsonl) · [results, label rule and misjudgments](docs/real-trajectories.md)

```bash
gh repo clone nireson/agent-drift-monitor && cd agent-drift-monitor
uv sync
uv run drift-monitor eval     # the real-trajectory evaluation, replayed offline (~1 s, no key)
uv run drift-monitor report swe-agent-dvc-7497-r3061   # one real run, step by step
uv run drift-monitor demo     # five synthetic agents, replayed offline
uv run drift-monitor watch    # supervise the Claude Code agents on this machine
```

## Why I built this

I run many coding agents at once. Sometimes one decides the invoice template needs a redesign when I asked it to fix a rounding test, or reruns the same failing build eight times, and I notice an hour later. I didn't want to babysit terminals or pay a large model to watch them. Every agent already writes a log, so this tool reads it, works out what the agent was asked to do, and checks with a small model whether it still is.

## Results on real agents

I converted 23 runs from three public datasets and labelled each by a fixed rule that never uses the judge: the same call with the same output 5+ times in a row is a loop, 10+ minutes of real silence is a stall, and a solved run with no repeated call is a control. Labels were committed before any model saw them.

Same runs, code and prompts; one run per model:

| | claude-haiku-5-5 (API, 2026-12-09) | qwen3.5:9b (local, Ollama, 2026-12-08) |
| :-- | --: | --: |
| Loops flagged at all (first called "looping") | 11/11 (9) | 11/11 (8) |
| Stalls flagged at all (first called "stuck") | 2/2 (0) | 2/2 (1) |
| False alarms on 10 controls | 0 | 1 |
| Judge calls, failed | 89, 0 | 83, 0 |
| Tokens in / out | 255,093 / 11,506 | 141,285 / 5,438 (own tokenizer) |
| Cost of the run | $0.031 | $0 |
| Time in judge calls | 149 s (1.7 s a call) | 1,196 s (14.4 s a call, busy laptop) |

What I saw: Claude left all 10 controls alone, where qwen flagged a resolved Claude 3.7 Sonnet run as "drifting". It called two Claude 3.7 Sonnet loops "looping" at calls 52 and 60, where qwen said "drifting" at 13 and 24. Neither model was reliable on the verdict type: Claude's first flag on both stalls was "looping" or "drifting", and it said "stuck" only once the silence had started. One run each, so single-case differences are within noise. The readers were fixed after qwen's first run on these runs, so neither run here is strictly held out; that first qwen run (11/11 loops, 2/2 stalls, 0 false alarms) is [logged](evals/real/run-1-heldout-qwen3.5-9b.txt) too.

`drift-monitor eval` replays the Claude run; add `--replay-file evals/real/replay-qwen3.5-9b.json` for qwen's.

<img src="docs/term-eval.png" alt="Terminal: tail of drift-monitor eval, the Claude run" width="100%">

**Cost.** A Claude Haiku 5.5 check reads about 2,900 input tokens and writes about 130: $0.00035 at $0.10 / $0.50 per million (no caching used), about 1.4 cents per busy agent-hour at most. Local models cost $0 but run slower. Idle or unchanged agents are not re-judged. [Operations: cost, thresholds, false alarms, rollout](docs/operations.md)

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). The `eval`, `report` and `demo` commands replay recorded verdicts and need no model, login or API key.

```bash
uv tool install .                # adds the drift-monitor command
drift-monitor doctor             # check that transcripts and the judge are reachable
drift-monitor watch              # run the supervisor; verdicts print live
```

The default judge is Claude Haiku 5.5 through your Claude Code login (`claude-cli`). For the API, `uv sync --extra api`, set `judge = "anthropic"`, and run `ant auth login` or set `ANTHROPIC_API_KEY`; the monitor says so if neither is there. The free local option is Ollama; put this in `~/.config/agent-drift-monitor/config.toml` (all options are in [`config.example.toml`](config.example.toml)):

```toml
judge = "ollama"
judge_model = "qwen3.5:9b"
judge_base_url = "http://localhost:11434/v1"
```

To judge the real set live: `uv run drift-monitor eval --judge anthropic --model claude-haiku-5-5` (about 3 cents) or `ollama pull qwen3.5:9b && uv run drift-monitor eval --judge ollama` (free). Rebuild the set from raw files: `scripts/fetch_trajectories.py`, then `scripts/build_real_set.py`.

Tests: `uv run pytest` (no network) and `uv run ruff check .`; CI also runs the demo and the replay.

## How it works

1. **Track.** Each transcript is tailed; the agent's first prompt is its goal.
2. **Signal.** Free counters spot repeated failing calls, error streaks and stalls, and go into the prompt as facts.
3. **Judge.** Every 90 seconds, each changed agent gets one small-model call: `on_task`, `drifting`, `looping`, `stuck` or `done`, with a reason and a nudge.
4. **Act.** An alert, and a nudge recorded by default (or typed into the agent's tmux pane if you opt in).

Other agents' logs go through a reader (`drift-monitor convert --format swe-agent runs.jsonl`). More: [how it works](docs/how-it-works.md) · [synthetic demo](docs/synthetic-demo.md) · [write a reader](docs/adapting.md).

## Limitations

- Live watching covers Claude Code only; other formats are converted and judged after the fact.
- 23 real runs is a small sample with mechanical labels, and I have no drift results on real data.
- Stall timing on the SWE datasets is simulated; stalls were tested on two weave-agent runs.
- The verdict type is less reliable than the flag itself.

Full list: [docs/limitations.md](docs/limitations.md).

## Want this for your team?

A team supplies where its agents' logs live, what "on task" means per job, and where nudges go ([docs/adapting.md](docs/adapting.md)). I set up this kind of supervision through [Tidemill](https://tidemillworks.com), or you can hire me on [Upwork](https://www.upwork.com/freelancers/~013b6b47ed435118a5).

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE). Third-party data and its licences: [SOURCES.md](SOURCES.md).
