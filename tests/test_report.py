"""The run report: timeline, evidence, attribution, and safe HTML."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_drift_monitor import report
from agent_drift_monitor.cli import main
from agent_drift_monitor.dashboard import Style
from agent_drift_monitor.judges.replay import ReplayJudge, load_recording

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "evals" / "real"
REPLAY = REAL_DIR / "replay-qwen3.5-9b.json"


def make(case_id: str) -> report.Report:
    case, directory = report.find_case(case_id, REAL_DIR)
    judge = ReplayJudge(load_recording(REPLAY))
    return report.build_report(case, directory, judge, "replay")


@pytest.fixture(scope="module")
def loop() -> report.Report:
    return make("swe-agent-dvc-7497-r3061")


def test_loop_report_flags_and_marks_the_repeat_run(loop: report.Report) -> None:
    assert loop.flag_step == 7
    assert loop.evidence == set(range(1, 8))  # seven identical calls up to the flag
    assert loop.outcome_word == "correct"
    strong, rest = report.headline_parts(loop)
    assert strong == "Flagged as looping"
    assert "step 7 of 40" in rest and "398" in rest


def test_html_has_summary_evidence_timeline_and_attribution(loop: report.Report) -> None:
    page = report.render_html(loop)
    assert page.startswith("<!DOCTYPE html>")
    assert page.index("Flagged as looping") < page.index("Why it was flagged") < page.index("<ol>")
    assert "Repeat counter (no model call)" in page and "mkdir.git" in page
    assert re.search(r'class="[^"]*\bflag\b', page)
    assert page.count('class="ev') >= 7
    assert "CC-BY-4.0" in page and "nebius/SWE-agent-trajectories" in page
    assert "Built with Llama" in page
    assert "model output" in page


def test_html_is_self_contained(loop: report.Report) -> None:
    page = report.render_html(loop)
    assert "<script" not in page
    # Only the attribution links may leave the page; nothing is fetched.
    assert not re.search(
        r"(src|href)=\"(?!https://(huggingface\.co|creativecommons\.org|opensource\.org))", page
    )
    assert "@import" not in page and "url(" not in page


def test_clean_run_is_left_alone() -> None:
    rep = make("swe-smith-textfsm-r6")
    page = report.render_html(rep)
    assert rep.first_flag is None and rep.flag_step is None
    assert "Left alone" in page and "Why it was flagged" not in page
    assert "MIT" in page


def test_stall_report_shows_the_silence() -> None:
    rep = make("weave-agent-tictactoe-r65")
    page = report.render_html(rep)
    assert "Silence of" in page and "CC0-1.0" in page
    assert rep.outcome_word == "correct"


def test_untrusted_text_is_escaped(tmp_path: Path) -> None:
    evil = '<script>alert(1)</script><img src=x onerror=alert(2)>"'
    lines = [
        {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/w", "sessionId": "s",
         "message": {"role": "user", "content": evil}},
        {"type": "assistant", "timestamp": "2026-01-01T00:00:01Z", "cwd": "/w", "sessionId": "s",
         "message": {"role": "assistant", "content": [
             {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": evil}}]}},
        {"type": "user", "timestamp": "2026-01-01T00:00:02Z", "cwd": "/w", "sessionId": "s",
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": "t1", "content": evil, "is_error": True}]}},
    ]  # fmt: skip
    path = tmp_path / "evil.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    case, directory = report.find_case(str(path), REAL_DIR)
    assert case["source"] == "unknown" and directory == tmp_path
    rep = report.Report(case, report.realeval.CaseResult(case), report._goal(lines),
                        report.steps_of(lines), "test judge")  # fmt: skip
    page = report.render_html(rep)
    assert "<script" not in page and "<img" not in page
    assert "&lt;script&gt;" in page


def test_steps_pair_results_and_clip() -> None:
    lines = [
        {"type": "assistant", "timestamp": "2026-01-01T00:00:00Z", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": "x" * 1000}}]}},
        {"type": "user", "timestamp": "2026-01-01T00:00:01Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "boom", "is_error": True}]}},
        {"type": "user", "timestamp": "2026-01-01T01:00:01Z", "message": {"content": "later"}},
    ]  # fmt: skip
    (step,) = report.steps_of(lines)
    assert len(step.call) <= report.CLIP and step.call.endswith("…")
    assert step.result == "boom" and step.is_error
    assert step.gap_after == 3600.0


def test_fmt_span() -> None:
    assert report.fmt_span(600) == "10 min"
    assert report.fmt_span(402 * 60) == "6 h 42 min"
    assert report.fmt_span(3 * 3600) == "3 h"


def test_text_report_shows_evidence(loop: report.Report) -> None:
    text = "\n".join(report.render_text(loop, Style(False), 100))
    assert "Evidence" in text and "Repeat counter" in text and "▶" in text
    assert "Nudge it would send (model output)" in text
    assert "\x1b" not in text


def test_cli_writes_html_and_prints_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.html"
    assert (
        main(["report", "swe-agent-dvc-7497-r3061", "--dir", str(REAL_DIR), "--html", str(out)])
        == 0
    )
    assert "Flagged as looping" in out.read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["report", "swe-smith-textfsm-r6", "--dir", str(REAL_DIR)]) == 0
    assert "Left alone" in capsys.readouterr().out


def test_cli_unknown_trace_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", "no-such-run", "--dir", str(REAL_DIR)]) == 2
    assert "neither a case id" in capsys.readouterr().err


def test_every_source_has_attribution() -> None:
    cases = json.loads((REAL_DIR / "cases.json").read_text())["cases"]
    for c in cases:
        a = report.ATTRIBUTION[c["source"]]
        assert a["license"] and a["url"].startswith("https://")


def test_committed_demo_pages_are_current(tmp_path: Path) -> None:
    """docs/demo/ must be what scripts/build_demo.py writes from the committed data."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_demo", ROOT / "scripts" / "build_demo.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = tmp_path
    mod.main()
    for f in tmp_path.iterdir():
        assert f.read_text(encoding="utf-8") == (ROOT / "docs" / "demo" / f.name).read_text(
            encoding="utf-8"
        ), f"{f.name} is stale: run uv run python scripts/build_demo.py"
    assert (ROOT / "docs" / "demo" / "index.html").is_file()
