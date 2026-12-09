# agent-drift-monitor

![tests: pytest](https://img.shields.io/badge/tests-pytest-brightgreen)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A background supervisor that reads coding-agent transcripts and asks a small, cheap model one question about each agent: is it still doing what it was asked? It flags agents that drift, loop or get stuck, and writes a one-line nudge to get them back.

<p align="center">
  <img src="docs/report-desktop.png" alt="HTML run report for a Llama 3.1 SWE-agent run: flagged as looping at step 7 of 40, with the repeat counter, the judge's reason and the timeline" width="62%">
  <img src="docs/report-phone.png" alt="The same report on a phone" width="26%">
</p>

<img src="docs/term-report.png" alt="Terminal: drift-monitor report on the same run, showing the repeated call, the flag at step 7, the evidence and the model's nudge" width="100%">

`drift-monitor report <run> --html out.html` writes a static page like the one above for any run: a summary, the step where the monitor flagged it, the check that fired, and the timeline. Live demo: [docs/demo/](docs/demo/) (will be published on GitHub Pages). The shots are real runs on the public trajectories below, replaying recorded qwen3.5:9b verdicts (model output).

<picture>
  <source media="(max-width: 600px)" srcset="docs/real-loop.png">
  <img src="docs/real-demo.gif" alt="drift-monitor on real public runs: a Llama 3.1 SWE-agent run looping on 'mkdir.git' flagged at call 7 of 398, a resolved Claude 3.7 Sonnet run left alone, a weave-agent run flagged as stuck before a 6 h 42 min silence, and the scores">
</picture>

Replayed qwen3.5:9b verdicts on public agent trajectories (nebius SWE-agent, CC-BY-4.0, Built with Llama; SWE-smith, MIT; weave-agent, CC0; see [SOURCES.md](SOURCES.md)). Agent lines are the agents' own, clipped; reasons and nudges are model output. The SWE runs have no timestamps, so their clock is synthetic.

**Real-data result (held out):** on 23 public agent runs, a local 9B judge flagged **all 11 loops** (7 first called "looping") and **both stalls**, and raised **0 false alarms on 10 resolved runs**. The four long loops were caught at tool call 7 to 18 of runs that went on for 260 to 398 calls. [Log](evals/real/run-1-heldout-qwen3.5-9b.txt) · [results, label rule and misjudgments](docs/real-trajectories.md)

```bash
gh repo clone nireson/agent-drift-monitor && cd agent-drift-monitor
uv sync
uv run drift-monitor eval     # the real-trajectory evaluation, replayed offline (~1 s)
uv run drift-monitor report swe-agent-dvc-7497-r3061   # one real run, step by step
uv run drift-monitor demo     # five synthetic agents, replayed offline (~5 s)
uv run drift-monitor watch    # supervise the Claude Code agents on this machine
```

## Why I built this

I run a lot of coding agents at once: interactive Claude Code sessions, the sub-agents they spawn, and scheduled jobs. Most of the time they do the work. Sometimes one decides the invoice template needs a redesign when I asked it to fix a rounding test, or runs the same failing build eight times in a row, and I don't notice until I check that terminal an hour later. I didn't want to babysit terminals, and I didn't want to pay a large model to watch them. Every agent already writes a log, so the information is there. This tool reads it, works out what each agent was asked to do, and checks with a small model whether it is still doing that.

## Results on real agents

I converted 23 runs from three public datasets (SWE-agent on Llama 3.1, SWE-agent on Claude 3.7 Sonnet and GPT-4o via SWE-smith, and weave-agent) and labelled each one with a fixed rule that never uses the judge: the same call with the same output 5+ times in a row is a loop, 10+ minutes of real silence is a stall, and a run the dataset marks as solved with no repeated call is a control. The labels were committed before any model saw the runs.

| Run | Loops flagged (as "looping") | Stalls flagged | False alarms on 10 controls | Log |
| :-- | --: | --: | --: | :-- |
| 1, held out | 11/11 (7) | 2/2 | 0 | [run-1-heldout](evals/real/run-1-heldout-qwen3.5-9b.txt) |
| 2, after reader fixes, not held out | 11/11 (8) | 2/2 | 1 | [run-live](evals/real/run-live-qwen3.5-9b.txt) |

`drift-monitor eval` replays run 2 (tail of its real output below).

<img src="docs/term-eval.png" alt="Terminal: tail of drift-monitor eval, with the confusion table and counters-vs-judge lines" width="100%">
 Run 1's raw verdicts are committed too (`evals/real/replay-run-1-heldout-qwen3.5-9b.json`), but they answer prompts from the reader before its fixes, so the current code cannot replay them.

**Counters vs the judge.** The free counters (no model call) fired on 9 of 11 loops but also on 3 of 10 resolved runs, because agents legitimately re-run tests. In run 1 the judge removed those 3 false alarms and caught the 2 loops the counters missed. The judge's weak spot is the verdict type: it read one agent's fix as "drifting" because the GitHub issue ended with "Thoughts?". That case is [examined in full](docs/real-trajectories.md#misjudgment-examined-a-fix-called-drift).

**Cost.** A check reads about 1,650 input tokens and writes about 70. That is about $0.0002 per check at Claude Haiku 5.5 prices, under a cent per busy agent-hour, and $0 on a local model. Idle, finished and unchanged agents are not re-judged, so they cost nothing. [Operations: cost, thresholds, false alarms, rollout](docs/operations.md)

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). The `eval` and `demo` commands need no model, login or API key.

```bash
uv tool install .                # adds the drift-monitor command
drift-monitor doctor             # check that transcripts and the judge are reachable
drift-monitor check --dry-run    # what one judge pass would send, and its cost
drift-monitor watch              # run the supervisor; verdicts print live
drift-monitor interventions -v   # the nudges it recorded
```

The default judge is Claude Haiku 5.5 through your Claude Code login. To use a local model instead, put this in `~/.config/agent-drift-monitor/config.toml` (all options are in [`config.example.toml`](config.example.toml)):

```toml
judge = "ollama"
judge_model = "qwen3.5:9b"
judge_base_url = "http://localhost:11434/v1"
```

To judge the real set live: `ollama pull qwen3.5:9b && uv run drift-monitor eval --judge ollama`. To rebuild it from the raw public files: `python scripts/fetch_trajectories.py`, then `uv run --with pyarrow python scripts/build_real_set.py`.

Tests: `uv run pytest` (no network) and `uv run ruff check .`. CI runs both, plus the demo and the real-trajectory replay.

## How it works

1. **Detect and track.** Each transcript is tailed from a saved byte offset. The agent's first prompt (and its latest instructions) is its goal.
2. **Signal.** Free counters look for the same call failing, error streaks and stalls. They go into the prompt as facts, and can override the model's label.
3. **Judge.** Every 90 seconds, each agent whose activity changed gets one small-model call: `on_task`, `drifting`, `looping`, `stuck` or `done`, with a reason and a nudge.
4. **Act.** An alert, and a nudge that is recorded by default (or typed into the agent's tmux pane if you opt in), rate-limited per agent.

Other agents' logs go through a reader: `drift-monitor convert --format swe-agent runs.jsonl` (also `swe-smith`, `weave-agent`). More: [how it works](docs/how-it-works.md) · [the synthetic demo and held-out agents](docs/synthetic-demo.md) · [write a reader for your agent's logs](docs/adapting.md).

## Limitations

- Live watching covers Claude Code only; other formats are converted and judged after the fact.
- 23 real runs is a small sample, the labels are mechanical proxies, and I have no drift results on real data.
- Stall timing on the SWE datasets is simulated (no timestamps); stalls were tested on two weave-agent runs.
- The verdict type is less reliable than the flag itself.

Full list: [docs/limitations.md](docs/limitations.md).

## Want this for your team?

A team supplies where its agents' logs live, what "on task" means for each job, and where nudges should go; [docs/adapting.md](docs/adapting.md) shows the reader step using the SWE-agent reader as the worked example. I set up this kind of supervision through [Tidemill](https://tidemillworks.com), or you can hire me on [Upwork](https://www.upwork.com/freelancers/~013b6b47ed435118a5).

## License

MIT. Copyright 2026 Nelson Ireson. See [LICENSE](LICENSE). Third-party data and its licences: [SOURCES.md](SOURCES.md).
