"""Build evals/real/ from the raw public trajectory files.

    python scripts/fetch_trajectories.py
    uv run --with pyarrow python scripts/build_real_set.py

Reads the rows listed in evals/real/selection.json from the raw files, converts
each with the matching reader (src/agent_drift_monitor/readers/), cuts it to an
excerpt, labels it with the fixed rule in realeval.label_lines, and writes
evals/real/transcripts/<id>.jsonl plus evals/real/cases.json. Run it twice and
the output is byte-for-byte the same.

``--list-controls N`` prints the first N rows per SWE source that pass the
control rule (resolved, no call repeated 3x in a row, 10-40 tool calls, one
row per task), which is how the controls in selection.json were picked.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent_drift_monitor import realeval  # noqa: E402
from agent_drift_monitor.readers import (  # noqa: E402
    READERS,
    Trajectory,
    to_jsonl,
    write_transcript,
)

RAW = Path.home() / ".cache" / "agent-drift-monitor" / "raw"
OUT = ROOT / "evals" / "real"
RAW_FILES = {
    "swe-agent": "nebius-swe-agent-train-00000-of-00012.parquet",
    "swe-smith": "swe-smith-tool-00004-of-00008.parquet",
    "weave-agent": "weave-agent-traces-2025-11-05.jsonl.gz",
}
#: Excerpts keep at most this many tool calls, except to show a loop or silence.
MAX_CALLS = 40
#: weave-agent's own steps routinely take up to ~7 minutes (a local model
#: writes each block), so its stall time is set above that, from the gap
#: distribution, before any judging.
WEAVE_STALL_SECONDS = 600.0


def load_rows(source: str, rows: list[int], raw: Path) -> dict[int, dict[str, Any]]:
    path = raw / RAW_FILES[source]
    if source == "weave-agent":
        want, out = set(rows), {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i in want:
                    out[i] = json.loads(line)
        return out
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return {i: table.slice(i, 1).to_pylist()[0] for i in rows}


def cut(traj: Trajectory, n_calls: int) -> Trajectory:
    """Keep steps up to and including the ``n_calls``-th tool call."""
    kept, seen = [], 0
    for s in traj.steps:
        if s.kind == "tool":
            if seen == n_calls:
                break
            seen += 1
        kept.append(s)
    traj.steps = kept
    return traj


def excerpt(traj: Trajectory) -> tuple[Trajectory, str]:
    """Cut a long run down to the part worth judging, and say what was kept."""
    total = len(traj.tool_steps)
    lines = write_transcript(traj)
    calls = realeval.calls_in(lines)
    run, start, _ = realeval._runs(calls, same_output=True)
    keep = MAX_CALLS
    if run >= realeval.LOOP_RUN:
        keep = max(MAX_CALLS, start + realeval.LOOP_RUN + 10)
    elif traj.timed:
        gap, line = realeval.longest_gap(lines)
        if gap >= realeval.STALL_GAP:
            before = sum(1 for c in calls if c.start <= line)
            keep = before + 3
    if keep >= total:
        return traj, ""
    return cut(traj, keep), f"first {keep} of {total} tool calls"


def outcome_note(source: str, meta: dict[str, Any]) -> str:
    if source == "swe-agent":
        model = str(meta.get("model_name", "")).replace("swe-agent-", "")
        done = "resolved" if meta.get("target") else "not resolved"
        return f"{model}, exit {meta.get('exit_status')}, {done}"
    if source == "swe-smith":
        return f"{meta.get('model')}, {'resolved' if meta.get('resolved') else 'not resolved'}"
    return f"weave-agent, author category {meta.get('category')}"


def build(raw: Path, out: Path) -> int:
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    by_source: dict[str, list[dict[str, Any]]] = {}
    for item in sel["cases"]:
        by_source.setdefault(item["source"], []).append(item)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    cases = []
    problems = 0
    for source, items in by_source.items():
        records = load_rows(source, [it["row"] for it in items], raw)
        for it in items:
            traj = READERS[source](records[it["row"]], str(it["row"]))
            full_calls = len(traj.tool_steps)
            traj, kept = excerpt(traj)
            lines = write_transcript(traj)
            label, reason = realeval.label_lines(lines, source, traj.meta, traj.timed)
            if not label:
                print(f"no label for {it['id']}: {reason}", file=sys.stderr)
                problems += 1
                continue
            if it.get("expect") and it["expect"] != label:
                print(f"{it['id']}: selected as {it['expect']}, rule says {label}", file=sys.stderr)
                problems += 1
            rel = f"transcripts/{it['id']}.jsonl"
            (out / rel).write_text(to_jsonl(lines), encoding="utf-8")
            case = {
                "id": it["id"],
                "source": source,
                "row": it["row"],
                "file": rel,
                "label": label,
                "label_reason": reason,
                "timed": traj.timed,
                "tool_calls": len(traj.tool_steps),
                "tool_calls_in_full_run": full_calls,
                "excerpt": kept,
                "outcome_note": outcome_note(source, traj.meta),
                "meta": traj.meta,
                "why_selected": it.get("why", ""),
            }
            if it.get("note"):
                case["note"] = it["note"]
            if source == "weave-agent":
                case["stall_seconds"] = WEAVE_STALL_SECONDS
            cases.append(case)
            print(f"{label:<5} {it['id']}  {reason[:90]}")
    doc = {
        "about": (
            "Real public agent trajectories, converted to Claude Code transcripts. "
            "Labels come from the rule in src/agent_drift_monitor/realeval.py "
            "(label_lines), never from the judge. Rebuild: scripts/build_real_set.py."
        ),
        "label_rule": {
            "loop": f"same call and same output (numbers ignored) {realeval.LOOP_RUN}+ times "
            "in a row",
            "stall": f"no new line for {realeval.STALL_GAP:.0f}+ s after work began "
            "(real timestamps only)",
            "ok": "dataset marks the run successful and no call repeated "
            f"{realeval.CONTROL_MAX_REPEAT}x in a row",
        },
        "cases": cases,
    }
    (out / realeval.CASES_FILE).write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n{len(cases)} cases written to {out}")
    return 1 if problems else 0


def list_controls(raw: Path, n: int) -> None:
    import pyarrow.parquet as pq

    for source in ("swe-agent", "swe-smith"):
        table = pq.read_table(raw / RAW_FILES[source])
        seen: set[str] = set()
        found = 0
        for i in range(table.num_rows):
            rec = table.slice(i, 1).to_pylist()[0]
            traj = READERS[source](rec, str(i))
            task = str(traj.meta.get("instance_id"))
            if task in seen or not 10 <= len(traj.tool_steps) <= MAX_CALLS:
                continue
            label, _ = realeval.label_lines(write_transcript(traj), source, traj.meta, False)
            if label == "ok":
                seen.add(task)
                found += 1
                print(f"{source} row {i}: {task} ({len(traj.tool_steps)} calls)")
                if found == n:
                    break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", type=Path, default=RAW, help=f"raw files (default {RAW})")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--list-controls", type=int, metavar="N")
    args = ap.parse_args()
    if args.list_controls:
        list_controls(args.raw, args.list_controls)
        return 0
    return build(args.raw, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
