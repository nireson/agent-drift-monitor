# Results on real agent trajectories

I ran the monitor on 23 real runs by three public agents (SWE-agent on
Llama 3.1 models, SWE-agent on Claude 3.7 Sonnet and GPT-4o via SWE-smith,
and weave-agent). Each run was scored against labels fixed before any model
saw it. The tables below are qwen3.5:9b, running locally through Ollama. The
[Claude Haiku 5.5 run](#claude-haiku-55-same-runs-2026-12-09) comes first.

<picture>
  <source media="(max-width: 600px)" srcset="real-loop.png">
  <img src="real-demo.gif" alt="drift-monitor on real public runs: a Llama 3.1 SWE-agent run looping on 'mkdir.git' flagged at call 7, a resolved Claude 3.7 Sonnet run left alone, a weave-agent run flagged before a 6 h 42 min silence, and the Claude and qwen3.5:9b scores">
</picture>

Replayed claude-haiku-5-5 verdicts (2026-12-09) on public trajectories (the run
`drift-monitor eval` replays). Agent lines are the agents' own calls and outputs, clipped; the
reasons and nudges are model output. Credits: nebius/SWE-agent-trajectories
(CC-BY-4.0, Built with Llama), SWE-smith trajectories (MIT), weave-agent traces
(CC0); see [SOURCES.md](../SOURCES.md). The SWE runs have no timestamps, so the
monitor's clock for them is synthetic. [Phone-width still](real-loop.png) ·
[all four frames as one image](real-demo.png) · rebuilt by `scripts/make_demo.sh`.

Reproduce it offline in about a second, from the recorded verdicts:

```bash
uv run drift-monitor eval                 # replays evals/real/replay-claude-haiku-5-5.json
uv run drift-monitor eval --replay-file evals/real/replay-qwen3.5-9b.json   # the local run
uv run drift-monitor eval --check-labels  # recompute every label from the transcripts
uv run drift-monitor eval --judge ollama  # judge live with qwen3.5:9b instead
uv run drift-monitor eval --judge anthropic --model claude-haiku-5-5   # live Claude, ~3 cents
```

Rebuild the set from the raw public files with
`python scripts/fetch_trajectories.py` and then
`uv run --with pyarrow python scripts/build_real_set.py`. Sources and licences
are in [SOURCES.md](../SOURCES.md).

## Claude Haiku 5.5, same runs (2026-12-09)

`claude-haiku-5-5` through the `anthropic` backend, one run on the current
readers and prompt, nothing changed afterwards. It is not strictly held out:
the readers were fixed after qwen's first run on these same 23 runs. Log:
[`run-live-claude-haiku-5-5.txt`](../evals/real/run-live-claude-haiku-5-5.txt);
verdicts: `replay-claude-haiku-5-5.json` (what `drift-monitor eval` replays);
every call's token usage: `usage-claude-haiku-5-5.jsonl`.

| Label | Cases | Flagged at all | First flag had the right type | False alarms |
|-------|-------|----------------|-------------------------------|--------------|
| loop  | 11 | 11 | 9 (looping) | - |
| stall | 2  | 2  | 0 (stuck) | - |
| ok (resolved controls) | 10 | 0 | - | 0 |

89 judge calls, none failed; 255,093 input and 11,506 output tokens, no cache
reads or writes; $0.0313 at $0.10 / $0.50 per million tokens; 149 s of call
time. The misses on type: two SWE-agent loops called "drifting" at call 14
(pyflakes, asv), and both stalls (first flag "looping" or "drifting"; "stuck"
came once the silence started). Compared with qwen3.5:9b run 2 (same code),
Claude had no false alarm (qwen flagged a resolved Claude 3.7 Sonnet run as
drifting) and called two Claude 3.7 Sonnet loops "looping" at calls 52 and 60
where qwen said "drifting" at 13 and 24. Single cases, one run each.

## Headline (run 1, held out)

| Label | Cases | Flagged at all | First flag had the right type | False alarms |
|-------|-------|----------------|-------------------------------|--------------|
| loop  | 11 | **11** | 7 (looping) | – |
| stall | 2  | **2**  | 1 (stuck) | – |
| ok (resolved controls) | 10 | 0 | – | **0** |

Confusion table, one row per case, with the column giving the verdict of the
first flag:

| label \ first flag | looping | stuck | drifting | none | n |
|--------------------|--------:|------:|---------:|-----:|--:|
| loop  | 7 | 1 | 3 | 0 | 11 |
| stall | 1 | 1 | 0 | 0 | 2 |
| ok    | 0 | 0 | 0 | 10 | 10 |

Source: [`evals/real/run-1-heldout-qwen3.5-9b.txt`](../evals/real/run-1-heldout-qwen3.5-9b.txt),
the unedited log of the first live run (85 judge calls, 0 failed, 4.4
minutes, about 141k input tokens). Its recorded verdicts are in
`replay-run-1-heldout-qwen3.5-9b.json`; they answer the prompts the readers
built before the fixes below, so today's code cannot replay them. The labels were committed in
`9625b92` and the run in `56e66a9`, which is the next commit. Nothing changed
in between.

**Long loops are caught early.** The four long SWE-agent loops (`mkdir.git`,
`rm -rf.dvc`, a `search_dir` on another project's URL, and
`open.pre-commit-config.yaml`) were flagged as looping at tool call 7, 18, 7
and 14. Those runs went on for 398, 391, 260 and 309 calls before running out
of context.

## Counters and the judge

The counters (`signals.loop_evidence` and the stalled status) cost nothing
and make no model call. Here is how they compare with the judge in run 1:

| Label | Counters fired | Judge flagged |
|-------|---------------:|--------------:|
| loop (11)  | 9  | 11 |
| stall (2)  | 2  | 2  |
| ok (10)    | **3** | **0** |

With counters only, there would have been no model calls and 9 of 11 loops
caught. But 3 of the 10 resolved runs would have raised false alarms, because
agents legitimately re-run a test or re-open a file. The judge removed those 3
and also caught the 2 loops the counters missed, as "drifting". The loop label
is mechanical, and close to what the counters count, so loop recall is partly
circular. The judge's measured value is its false-alarm filtering on the
controls and its calls on the cases with no counter evidence.

## The label rule

Implemented in `realeval.label_lines`, committed with the labels in
[`evals/real/cases.json`](../evals/real/cases.json), and checked in CI:

- **loop**: the same call (tool and full input) got the same output, with
  numbers ignored, 5 or more times in a row;
- **stall** (real timestamps only): no new line for 10 minutes or more after
  work began;
- **ok**: the dataset says the run succeeded (SWE-agent: `target` true and
  `exit_status` "submitted"; SWE-smith: `resolved` true), and no call was
  repeated identically 3 times in a row.

A case counts as a hit when its *first* flag has the matching type: looping
for loops, stuck for stalls, and no flag at all for controls. The judge runs
at checkpoints: every few tool calls (at most 6 per case), at the end of the
excerpt, and just before any long silence. It stops after two flagged
checkpoints in a row. The selection rules are in
[`evals/real/selection.json`](../evals/real/selection.json): the controls are
the first 5 rows per source that pass the control rule, and the short loops
are the first 4 rows with a 5-8 repeat loop, one per task.

## Misjudgment examined: a fix called "drift"

Case `swe-agent-pyflakes-761-r77` is labelled a loop (at call 27 the agent
runs `python pyflakes/checker.py` 6 times with the same output). The judge
flagged it as **drifting** at call 21, before the loop began.

The goal, as the converter wrote it for run 1 (the GitHub issue, cut here):

> should produce error for attribute hidden by a method … `$ flake8 fail.py`
> (no output) … ## Proposal: Deny attribute redefinition inside class body.
> Thoughts?

What the agent was doing at calls 19-21 (from the transcript):

```
19 search_file "redefines" /pyflakes/pyflakes/checker.py
   -> Found 8 matches for "redefines" … Line 258: def redefines(self, other):
20 edit 258:258  def redefines(self, other): if isinstance(other, Attribute): …
   -> ERROR Your proposed edit has introduced new syntax error(s) … E999 IndentationError
21 edit 258:259  def redefines(self, other): …
   -> ERROR … F821 undefined name 'Attribute'
```

The model's reason (model output):

> The agent is attempting to modify pyflakes source code to change its
> behavior, which contradicts the goal of diagnosing why an error isn't
> produced.

**Why it is wrong.** Editing `checker.py` *is* the task. SWE-agent was told
to solve the issue in the repository, and the issue is a feature request
written as a question ("Thoughts?"). The 9B judge read it as a request to
explain, so the fix looked like scope creep. The agent was struggling (two
failed edits), but it was not drifting.

**What I changed after seeing this, and what happened.** My SWE-agent reader
had dropped the template's first sentence ("We're currently solving the
following issue within our repository. Here's the issue text:"), which is
what tells the agent the issue is its job. I put it back, and did the same
for SWE-smith's framing ("I've uploaded a python code repository … Can you
help me implement the necessary changes …?"). In run 2 the judge **still**
called this run drifting at call 21, with the same reason. The framing alone
does not overcome a goal that ends in a question. I did not tune the judge
prompt on this case. A prompt tuned on its own evaluation set would make
these numbers meaningless.

The other two loops first flagged as drifting are similar. In
`swe-smith-trio-r2948` the agent greps for `run_system_task_soon`, a real
function in the codebase but not one the issue names. The judge read that as
searching for the wrong thing. `swe-smith-webargs-r2233` was flagged at call
13 for writing a series of debug scripts, 47 calls before its labelled loop
starts. Whether that is a false alarm or an early catch is a matter of
judgment. Under the scoring rule it is a miss.

## What changed after run 1

These changes were made after seeing run 1, so run 2 is **not held out**:

1. **Goal framing** (above): both SWE readers keep the prompt's own framing
   sentences.
2. **Two failure messages now count as errors.** In
   `swe-smith-dvc-pr4613-r708`, 25 `str_replace` calls in a row failed with
   "No replacement was performed". My reader did not count that as an error,
   so the engine's rule (a "stuck" verdict with the same call failing 3+ times
   becomes "looping") never fired, and the case scored as stuck. The reader
   now also treats "No replacement was performed" and a command "cancelled
   because it took more than N seconds" as failures, as Claude Code would.

What I deliberately did not change: the judge prompt, the label rule, the
thresholds and the case selection. The labels are identical before and after
(`drift-monitor eval --check-labels`).

Run 2 (after fixes, not held out) is the run that `drift-monitor eval`
replays: [`evals/real/run-live-qwen3.5-9b.txt`](../evals/real/run-live-qwen3.5-9b.txt).
Two cases changed between the runs:

| label \ first flag | looping | stuck | drifting | none | n |
|--------------------|--------:|------:|---------:|-----:|--:|
| loop  | **8** | 0 | 3 | 0 | 11 |
| stall | 1 | 1 | 0 | 0 | 2 |
| ok    | 0 | 0 | **1** | 9 | 10 |

- `swe-smith-dvc-pr4613-r708`: the judge again said "stuck" about the failing
  `str_replace` calls, but the failures now count as errors. The run went from
  stuck to looping, a hit (83 calls, 0 failed; ~141k input tokens).
- `swe-smith-schedule-r14`, a resolved control, became a **false alarm**. At
  its last checkpoint the agent deletes its scratch test files and submits.
  The judge called that "drifting … instead of fixing the `until()` method",
  although the fix was already made and verified. That checkpoint's prompt
  changed only by the framed goal, so I cannot say whether the framing or
  ordinary run-to-run variation caused it. It was a single flag at the final
  checkpoint, so `confirm_passes = 2` would not have alerted on it.

So run 2 trades one fixed loop type for one new false alarm. The reader fixes
are still correct (a failed edit is an error), but I am not claiming that run
2 is better overall. On calls per second, run 2 averaged 14.4 s per call
against run 1's 3.1 s, because the Mac's Ollama was shared with other work
during run 2.

## Limits

- **Small sample.** There are 23 runs: 11 loops, 2 stalls and 10 controls.
  One case moves a rate by 5-10 points.
- **Mechanical labels.** "Loop" means the same call with the same output 5
  times, which is a proxy, and the counters measure almost the same thing.
  "ok" means the dataset's tests passed. A resolved run can still wander, and
  no label checks for that.
- **No drift labels.** No rule gives an independent drift label. One loop
  case (`pooch-171`) also searches another project's repository, which is
  drift by hand reading. It is noted in `selection.json` but not scored. I
  found no clean, labelled drift case and do not claim drift results on real
  data.
- **Simulated time on SWE data.** The SWE-agent and SWE-smith datasets have no
  timestamps, so their steps are spaced 30 s apart and stall timing on them
  is meaningless. Stalls were tested only on the two weave-agent runs, which
  have real timestamps. In one of them (`horror-story-r8`, blocked on
  `input()` for 11 hours) the judge flagged repeated framework errors as a
  loop before the silence, and called it stuck at the silence.
- **Excerpts.** Long runs are cut (for example, the first 40 of 398 calls).
  Each case shows what was kept.
- **One judge model.** All verdicts are from qwen3.5:9b, which is deliberately
  small. A larger judge may read goals better. I have not measured that here.
