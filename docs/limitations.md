# Limitations

- **Live watching covers Claude Code only.** `watch` reads Claude Code
  transcripts. SWE-agent, SWE-smith and weave-agent logs can be converted and
  judged after the fact (`drift-monitor convert`), but a live watcher for
  another framework needs its reader to run as that agent writes its log
  ([adapting.md](adapting.md)).
- **The real-data evidence is small.** 23 public runs: 11 loops, 2 stalls
  and 10 resolved controls, judged by one local model. One case moves a rate
  by 5-10 points. Details and per-case logs are in
  [real-trajectories.md](real-trajectories.md).
- **Labels are mechanical proxies.** "Loop" means the same call with the same
  output 5 times in a row, which is close to what the counters count, so loop
  recall is partly circular. "ok" means the dataset's tests passed.
- **No drift results on real data.** I found no independent drift label, so
  I make no drift claim on real runs. Drift is only shown on the synthetic
  demo.
- **Stall timing on SWE data is simulated.** Those datasets have no
  timestamps, so steps are spaced 30 s apart. Stalls were tested only on the
  two weave-agent runs, which have real timestamps.
- **The verdict type is the weakest part.** On real loops the judge flagged
  every one, but 3 or 4 of 11 were first called something other than
  "looping". On goals written as a question or proposal, a 9B judge can read
  the fix as drift.
- **The judge can be wrong, and sure of itself.** Small models report high
  confidence by default, so `min_confidence` filters little. The defences are
  elsewhere: `min_tool_calls`, counters that override the label,
  `confirm_passes`, and record-only nudges by default.
- **The Claude Code transcript format is not a public API.** The parser skips
  lines it doesn't recognise, but a format change could reduce what it sees.
- **Goals.** An agent with no prompt the parser can find is listed but never
  judged. Only the wrapper format of the orchestrator I use is unwrapped.
- **"Finished" is detected only for sub-agents.** A finished interactive
  session looks `idle`, which is also never judged.
- **Steering only works in tmux.** Outside tmux a nudge is something you read
  and paste yourself.
- **The Claude judges are tested against request shape only.** Neither
  `claude-cli` nor `anthropic` runs against a live Claude model in CI.
- **In-process sub-agents** that log into their parent's transcript are
  folded into the parent.
