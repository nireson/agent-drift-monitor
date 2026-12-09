# Running it across a fleet

This page is for whoever runs the agents. It covers what the monitor costs,
which thresholds matter, how false alarms are handled, and how I would roll it
out to many agents. Where there is a number, it comes from a committed log or
from the config defaults, and the source is named.

## What it does on each pass

1. **Poll** (every `poll_interval`, 5 s): tail each transcript from its saved
   byte offset and recompute each agent's status. No model call.
2. **Counters** (free): the same call repeated, the same error repeated, the
   same command stem failing with different flags, an error streak, a stall.
   See `signals.py`.
3. **Judge** (every `eval_interval`, 90 s): one small-model call per agent
   *whose transcript changed* since it was last judged. Idle and finished
   agents, and agents quiet for over 30 minutes, are not judged. The counters
   go into the prompt as evidence.
4. **Engine checks on the verdict**: a "stuck" verdict with the same call
   failing 3+ times becomes "looping". A "looping" verdict without counter
   evidence becomes "unclear". This is the engine's own rule, not the model's.
5. **Act**: an alert and a nudge, rate-limited per agent. By default the
   nudge is only recorded (`intervene = "record"`).

## What it costs

Measured on Claude Haiku 5.5 over the real-trajectory run
([`evals/real/usage-claude-haiku-5-5.jsonl`](../evals/real/usage-claude-haiku-5-5.jsonl),
89 calls, 2026-12-09): one judge call reads about **2,900 input tokens** and
writes about **130**. At $0.10 / $0.50 per million tokens (see `cost.py`; no
prompt caching was used) that is about **$0.00035 per call**, **$0.031** for
the whole run. The qwen3.5:9b run
([`run-live-qwen3.5-9b.txt`](../evals/real/run-live-qwen3.5-9b.txt)) counted
about 1,700 input tokens per call with its own tokenizer.

An agent that changes on every pass is judged at most 40 times an hour at the
default 90 s interval. That comes to **about 1.4 cents per busy agent-hour** (40 x $0.00035) on
Haiku, and $0 on a local model. Agents that are idle, finished or unchanged
cost nothing, because no call is made. On the local qwen3.5:9b, calls
averaged **3.1 s** in run 1 (the `seconds` fields in the recording), on a Mac
shared with other work. A pass over many agents runs its calls in parallel
(`judge_concurrency`, default 4).

## Thresholds

| Key | Default | What it trades |
|-----|---------|----------------|
| `stall_seconds` | 240 | Set it above your agents' normal step time. weave-agent's own model takes up to ~7 minutes per step, so its runs were evaluated at 600; at 240 nearly every weave step would look like a stall. |
| `min_confidence` | 0.6 | Actionable verdicts below this are logged, not acted on. |
| `min_tool_calls` | 2 | A brand-new agent is not judged until it has done something. Small judges like to call a fresh agent "drifting". |
| `confirm_passes` | 1 | Set it to 2 to need two actionable verdicts in a row before alerting. It costs one more pass of delay (90 s by default). |
| `judge_max_idle` | 1800 | Agents quiet for longer are listed but not judged, so restarting the monitor doesn't judge every old session. |
| `eval_interval` | 90 | Detection delay against cost. Halving it at most doubles calls, and only for agents that keep changing. |

## False alarms

What the real data says (run 1, held-out, [results](real-trajectories.md)):

- **Counters alone are not enough.** A rule of "the same call made 3 times"
  fired on **3 of 10** resolved control runs. Agents legitimately re-run a
  test or re-open a file. The judge flagged **0 of 10** controls in run 1 and
  1 of 10 in run 2 (a single flag at the last checkpoint, on an agent tidying
  up before it submitted). Its job is mostly to say no to the counters.
- **The judge alone over-reads goals.** On one real loop it called the
  agent's fix "drift", because the issue was written as a proposal. Its
  verdict type is the weakest part. Whether something is wrong is more
  reliable than what kind of wrong it is.

How to handle them:

- **Start record-only.** `intervene = "record"` writes each nudge to
  `interventions.jsonl` and types nothing. Review it with
  `drift-monitor interventions` for a few days before letting anything reach
  an agent.
- **Use `confirm_passes = 2`** on agents where a wrong nudge is expensive,
  such as customer-facing ones. In run 2 the one false alarm was a single
  flag, so this setting would have held it back. All four long loops were
  flagged at two consecutive checkpoints, so for them it only delays the
  alert by one pass.
- **Treat the verdict type as a hint.** Route every actionable verdict to the
  same place, and let the evidence line (`saw … ×N`) and the reason carry the
  detail.

## Rolling it out to many agents

1. **One watcher per machine.** `drift-monitor install-service` runs `watch`
   under launchd or systemd. It discovers every transcript under
   `CLAUDE_HOME` on its own, so new agents need no registration.
2. **Another agent framework?** Write a reader
   ([adapting.md](adapting.md)). For live use, the reader has to run as the
   other agent writes its log. `drift-monitor convert` is the batch version.
3. **Scope it.** Use `watch_only` and `ignore` (substring matches on the
   working directory) to start with one team's repos.
4. **Pick the judge.** Use a local model where data must stay on the machine
   (Ollama, `judge = "ollama"`). Use Haiku through `claude-cli` or `anthropic`
   where you want the stronger model. Prompts carry the goal and the last 30
   events, clipped to 160 characters each, so the full transcript never
   leaves the machine.
5. **Record for a week.** Read the interventions log, count false alarms per
   team, and adjust `stall_seconds`, `min_confidence` and `confirm_passes`.
6. **Then route alerts** to wherever the team already looks (a `Notifier`
   sender for Slack or email). Turn on tmux nudges only for agents running in
   tmux, and only after the record-only week.
7. **Re-score after changes.** Use `drift-monitor eval` on your own labelled
   runs, built the way `evals/real/` is, so that a prompt or threshold change
   is checked against runs it was not tuned on.

## Where it fails

- **Verdict type**: 4 of 11 real loops (3 after the reader fixes) were first
  flagged as something other than "looping" (see [real-trajectories.md](real-trajectories.md)).
- **Goals that are not instructions.** An issue written as a question or a
  proposal reads to a small judge as "discuss", not "fix".
- **Runs with no timestamps.** Stall timing on the SWE datasets is simulated,
  so stalls were tested only on the two weave-agent runs.
- **Logs written at the end of a run** can be judged afterwards but not
  watched live.
