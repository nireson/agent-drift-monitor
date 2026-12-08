# Write a reader for your agent's logs

The monitor reads Claude Code transcripts. To use it with any other agent, you
write a reader: a function that turns one run from your agent's log into a
goal plus a list of steps. A shared writer turns that into Claude Code's
transcript format, and from there the signals, the judge, alerts and nudges
work unchanged.

The worked example is the SWE-agent reader,
[`src/agent_drift_monitor/readers/swe_agent.py`](../src/agent_drift_monitor/readers/swe_agent.py)
(about 100 lines). It reads the public
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
data that the [real-trajectory evaluation](real-trajectories.md) runs on. Two
more readers sit beside it: `swe_smith.py` (OpenAI-style chat with
`<function=…>` calls) and `weave_agent.py` (blocks with real timestamps).

## Steps

1. **Get one real run as a Python dict.** One JSON object per line of a JSONL
   file is the easiest shape. For SWE-agent, a run is
   `{"instance_id", "target", "exit_status", "trajectory": [{"role", "text"}, …]}`.

2. **Find the goal.** This is what the agent was asked to do, and the judge
   measures drift against it. SWE-agent's first `user` entry wraps the GitHub
   issue in a long template, so the reader keeps only the text between
   `ISSUE:` and `INSTRUCTIONS:` (`goal_of`). Without a goal the monitor will
   not judge the agent at all, because there is nothing to drift from.

3. **Find each action and its result.** In SWE-agent, an `ai` entry ends with
   one command in a fenced block (`command_of`), and the next `user` entry is
   what the shell printed. Make each one a
   `Step(kind="tool", tool=…, tool_input={"command": …}, result=…)`. Put the
   most telling part of the input in `command`, because the monitor shows the
   tool name plus that field. The SWE-smith reader writes
   `view /testbed/x.py` there, not just `view`, so viewing two files never
   looks like the same call twice.

4. **Decide what counts as an error.** Claude Code marks a result as an error
   when the command fails. Most logs keep no exit code, so
   `looks_like_error` matches a narrow set of failure texts (`command not
   found`, tracebacks, `No such file or directory`, `N failed`). If your log
   has a real exit code or status, use that instead.

5. **Keep the agent's own words as text.** The reasoning before a command
   goes in `Step.text`, and a reply with no command becomes
   `Step(kind="say")`. The judge reads both. Leave out framework bookkeeping
   that the agent did not write.

6. **Use real timestamps if you have them.** Set `Step.ts` (and
   `result_ts`) from the log, and a long silence becomes a real stall. With no
   timestamps the writer spaces steps 30 s apart. That is enough for loop and
   drift checks, but it means stall timing on that data is not real.

7. **Never raise.** Skip entries you cannot use and count them in
   `traj.skipped`. One bad line should cost that line, not the run. The tests
   in [`tests/test_readers.py`](../tests/test_readers.py) feed each reader
   non-dict entries, missing text, unknown roles and broken JSON.

8. **Register it and convert.** Add it to `READERS` in
   `readers/__init__.py`, then:

   ```bash
   drift-monitor convert --format swe-agent runs.jsonl --claude-home ./converted
   CLAUDE_HOME=./converted drift-monitor check -v
   ```

   `check` judges the converted runs once and prints each verdict next to the
   events it was based on. Read a few. If a verdict looks wrong, the cause is
   usually the reader, such as a goal that is really boilerplate or a result
   that should have been an error.

9. **Label a handful of runs before trusting it.** Choose a rule that does
   not use the judge. My rule: the same call with the same output 5 times in a
   row is a loop, and a run the dataset marks as solved, with no call repeated
   3 times, is a control. Run `drift-monitor eval --judge ollama` on them, and
   see [real-trajectories.md](real-trajectories.md) for what this turned up on
   public data.

## What else a team supplies

- **Where the logs are**, and how often they are written. A watcher works by
  tailing them, so a log written only at the end of a run can be judged
  afterwards but not watched live.
- **What "on task" means for each kind of job.** Usually this is the
  opening request. For long-running agents it is the newest instruction,
  which the judge prompt already handles.
- **Where nudges and alerts go.** The default records them to a file
  (`intervene = "record"`). `tmux` types the nudge into the agent's pane.
  Slack, email or a ticket is a small `Notifier` sender.

Thresholds, false alarms and rolling this out across many agents are covered
in [operations.md](operations.md).

Want this for your team? I build this kind of setup through
[Tidemill](https://tidemillworks.com).
