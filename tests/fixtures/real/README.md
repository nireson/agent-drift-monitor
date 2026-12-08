# Real-data test fixtures

These are short slices of raw records from public datasets, used to test the
readers and the loop and stall signals on real agent output. Each slice keeps
the record's own field names. Long texts are cut and marked `[fixture cut]`,
and each system prompt is replaced with a placeholder. Full credit and
licences are in [SOURCES.md](../../../SOURCES.md).

| File | Source (row in the fetched file) | Licence | What it shows |
|------|----------------------------------|---------|---------------|
| `swe-agent-dvc-7497-r3061.json` | nebius/SWE-agent-trajectories, row 3061: the issue and the first 8 steps | CC-BY-4.0 (Llama 3.1 outputs, built with Llama) | `mkdir.git` failing with `command not found` 8 times in a row |
| `swe-smith-textfsm-r6.json` | SWE-bench/SWE-smith-trajectories, row 6: the first 12 messages | MIT | a resolved run: explore, reproduce, edit |
| `weave-agent-tictactoe-r65.json` | jdpressman/weave-agent-traces-2025-11-05, row 65: the bootstrap block and blocks 170-196 | CC0-1.0 | server read timeouts, then 6.7 hours of silence (real timestamps) |
