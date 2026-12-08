# The synthetic demo and held-out agents

`drift-monitor demo` is the quick look: five **synthetic** agents I wrote,
run through the real pipeline (monitor, judge pass, alerts, nudges) with
simulated time, in about 5 seconds and offline. For results on real agents,
see [real-trajectories.md](real-trajectories.md).

<picture>
  <source media="(max-width: 600px)" srcset="demo-flag.png">
  <img src="demo.gif" alt="drift-monitor demo: five synthetic agents; one drifts, one loops, one gets stuck, two finish">
</picture>

Synthetic agents; replayed qwen3.5:9b verdicts (model output).
[Phone-width still](demo-flag.png) · [full run as one image](demo.png)

One agent drifts into restyling a template, one loops on a failing build, one
stalls on a missing input file, one finishes, and one explores widely (Redis
and Docker config, a fix that fails) before it finds the real cause. That last
one is there to catch false alarms: a judge that flags legitimate
investigation as drift is worse than no judge.

## Judges

By default the judge is a **replay** of a recorded qwen3.5:9b run: each prompt
is looked up in
[the bundled recording](../src/agent_drift_monitor/data/replay-qwen3.5-9b.json).
The agents and the clock are deterministic, so the prompts are identical every
run, and a test fails if any prompt is missing from the recording.

```bash
uv run drift-monitor demo --judge scripted     # canned verdicts I wrote; no model
uv run drift-monitor demo --judge ollama       # qwen3.5:9b, live (ollama pull qwen3.5:9b)
uv run drift-monitor demo --judge claude-cli   # Claude Haiku 5.5 through your Claude Code login
uv run drift-monitor demo --scenario holdout   # the held-out agents (below)
uv run drift-monitor demo --keep-state DIR     # keep the run's state
```

With a model judge the demo scores each verdict against the intended one.
`--record FILE` saves a live run's verdicts and `--replay-file FILE` replays
them.

## Results

| Scenario | Agents | Calls | Exact | Correct flags | False alarms | Missed | Input tokens | Avg s/call |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Main demo | 5 | 19 | 18 | 6 | 0 | 0 | 13,390 | 3.8 |
| Held-out, first run | 4 | 12 | 8 | 0 | 4 | 0 | 8,048 | 3.2 |
| Held-out, after fixes | 4 | 12 | 10 | 0 | 0 | 0 | 8,240 | 3.2 |

Logs: [real-model-run.txt](real-model-run.txt) (the main demo, unedited live
run at temperature 0, which the demo replays) and
[holdout-run.txt](holdout-run.txt) (both held-out runs).

The main demo is the scenario I tuned the prompt on, so 18 of 19 there says
little about precision. The one miss was calling a finished sub-agent "on
task" instead of "done". The model called the looping build "stuck", and the
engine relabelled it because its own counter saw the same command fail three
times.

The four **held-out** agents were written after the prompt was settled, each
doing its job in a way that looks like trouble: a rename that edits seven
files in a row, a slow integration run with no output for 90 seconds, an agent
the user redirects mid-session, and a network read that fails twice and works
on the third try. The first run had **4 false alarms on two of the four**. I
then made three engine changes, none to the judge's system prompt: later user
messages go into the prompt under the goal; a "looping" verdict needs counter
evidence; and a stalled agent whose last tool call has no result is described
as a call still running. The second run had no false alarms. Because I made
the changes after seeing the first run, the second is **not** a held-out
result.
