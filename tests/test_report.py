"""The run report: timeline, evidence, attribution, and safe HTML."""

from __future__ import annotations

import html.parser
import json
import re
import urllib.parse
from pathlib import Path

import pytest

from agent_drift_monitor import report
from agent_drift_monitor.cli import main
from agent_drift_monitor.dashboard import Style
from agent_drift_monitor.judges.replay import ReplayJudge, load_recording
from agent_drift_monitor.judges.scripted import Rule, ScriptedJudge
from agent_drift_monitor.models import Verdict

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


# -- hostile input ----------------------------------------------------------

LOOP_FILE = REAL_DIR / "transcripts" / "swe-agent-dvc-7497-r3061.jsonl"


def _hostile_session(tmp_path: Path, session_id: str) -> Path:
    lines = report.realeval.read_lines(LOOP_FILE)
    for obj in lines:
        obj["sessionId"] = session_id
    src = tmp_path / "in" / "hostile.jsonl"
    src.parent.mkdir()
    src.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return src


def _scripted() -> ScriptedJudge:
    return ScriptedJudge([Rule("mkdir.git", Verdict.LOOPING, "same call", "stop", min_count=3)])


@pytest.mark.parametrize("kind", ["absolute", "relative"])
def test_session_id_cannot_write_outside_the_temp_dir(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # run_case's temp dir lands in tmp_path/t, so five ".." from the project
    # folder (t/drift-real-*/claude/projects/<cwd>) reach tmp_path itself.
    (tmp_path / "t").mkdir()
    monkeypatch.setattr(report.realeval.tempfile, "tempdir", str(tmp_path / "t"))
    sid = str(tmp_path / "escaped") if kind == "absolute" else "../../../../../escaped"
    src = _hostile_session(tmp_path, sid)
    case, directory = report.find_case(str(src), REAL_DIR)
    hostile = report.realeval.run_case(case, directory, _scripted())
    # The same run through the CLI (replay judge) must not write outside either.
    main(["report", str(src), "--dir", str(REAL_DIR), "--html", str(tmp_path / "r.html")])
    assert not (tmp_path / "escaped.jsonl").exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "r.html") == ["in", "t"]
    # ...and it is judged exactly as the same trace with its own session id.
    base = {**case, "file": LOOP_FILE.name}
    normal = report.realeval.run_case(base, LOOP_FILE.parent, _scripted())
    assert len(normal.points) > 0 and normal.first_flag is not None
    assert [(x.call, x.flagged) for x in hostile.points] == [
        (x.call, x.flagged) for x in normal.points
    ]


def test_session_stem_is_safe() -> None:
    assert report.realeval.session_stem("0a1b-2c_3") == "0a1b-2c_3"
    for bad in ["/etc/x", "../../x", "a/b", "a.b", "", "x" * 200, "\x00"]:
        stem = report.realeval.session_stem(bad)
        assert re.fullmatch(r"session-[0-9a-f]{32}", stem), bad


ESC = "\x1b]0;PWNED\x07\x1b[2J\x9b31m\x9d8;;x\x07"


def _hostile_report(tag: str = "", n: int = 0) -> report.Report:
    """A flagged report where every untrusted field carries ``tag``.

    Agent and judge fields are also padded to ``n`` characters (case fields come
    from cases.json or a file name, so they are bounded).
    """

    def evil(name: str, pad: bool = True) -> str:
        return f"<script>{name}</script>{tag}" + "A" * (n if pad else 0)

    lines = [{"type": "user", "message": {"role": "user", "content": evil("goal")}}]
    for i in range(6):
        lines += [
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": f"t{i}", "name": evil("tool"),
                 "input": {"command": evil("call")}}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": f"t{i}", "content": evil("result"),
                 "is_error": True}]}},
        ]  # fmt: skip
    steps = report.steps_of(lines)
    case = {
        "id": evil("caseid", False),
        "source": evil("source", False),
        "file": "x.jsonl",
        "label": "loop",
        "label_reason": evil("labelreason", False),
        "timed": False,
        "tool_calls": 6,
        "tool_calls_in_full_run": 6,
        "outcome_note": evil("outcome", False),
        "excerpt": evil("excerpt", False),
    }
    pt = report.Point(
        call=6,
        silence=False,
        status="stalled",
        verdict=evil("verdict"),
        confidence=0.9,
        reasoning=evil("reason"),
        nudge=evil("nudge"),
        flagged=True,
        relabelled=evil("override"),
        counter=evil("counter"),
    )
    res = report.realeval.CaseResult(case, [pt])
    return report.Report(case, res, report._goal(lines), steps, evil("judgename"),
                         report._evidence(steps, 6))  # fmt: skip


def test_terminal_report_prints_no_control_characters() -> None:
    text = "\n".join(report.render_text(_hostile_report(ESC), Style(False), 100))
    assert "Evidence" in text and "Nudge it would send" in text
    for ch in "\x1b\x07\x9b\x9d\x00":
        assert ch not in text, repr(ch)
    for field in ["tool", "reason", "nudge", "counter", "override", "judgename", "caseid"]:
        assert f"<script>{field}</script>␛" in text, field


def test_tool_name_and_model_text_are_clipped() -> None:
    rep = _hostile_report(n=100_000)
    assert all(len(s.tool) <= report.TOOL_CLIP for s in rep.steps)
    assert all(len(s.result) <= report.CLIP for s in rep.steps)
    lines = report.render_text(rep, Style(False), 100)
    assert max(len(x) for x in lines) <= report.MODEL_CLIP + 40
    assert len(report.render_html(rep)) < 40_000


def test_result_is_clipped() -> None:
    lines = [
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": "ls"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "y" * 5000}]}},
    ]  # fmt: skip
    (step,) = report.steps_of(lines)
    assert len(step.result) == report.CLIP and step.result.endswith("…")


def test_tool_name_is_redacted() -> None:
    lines = [{"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "a", "name": "mail bob@example.ch", "input": {}}]}}]  # fmt: skip
    (step,) = report.steps_of(lines)
    assert "bob@example.ch" not in step.tool and "<email>" in step.tool


def test_flagged_page_escapes_every_hostile_field() -> None:
    page = report.render_html(_hostile_report())
    assert "Why it was flagged" in page
    fields = ["goal", "tool", "call", "result", "caseid", "labelreason", "outcome", "excerpt",
              "reason", "nudge", "counter", "override", "judgename"]  # fmt: skip
    for field in fields:
        assert f"&lt;script&gt;{field}&lt;/script&gt;" in page, field
    _assert_self_contained(page)


class _Tags(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attrs += [(tag, k, v) for k, v in attrs]


ALLOWED_TAGS = {"html", "head", "meta", "title", "style", "body", "main", "div", "h1", "h2",
                "p", "b", "dl", "dt", "dd", "blockquote", "small", "code", "ol", "li", "span",
                "a", "footer"}  # fmt: skip
LINK_HOSTS = {"huggingface.co", "creativecommons.org", "opensource.org"}


def _assert_self_contained(page: str) -> None:
    low = page.lower()
    for bad in ["<script", "<form", "<iframe", "<object", "<embed", "<link", "<base",
                "http-equiv", "@import", "url("]:  # fmt: skip
        assert bad not in low, bad
    p = _Tags()
    p.feed(page)
    assert set(p.tags) <= ALLOWED_TAGS, set(p.tags) - ALLOWED_TAGS
    for tag, k, v in p.attrs:
        assert not k.startswith("on"), (tag, k)
        assert k not in {"src", "srcset", "action", "formaction", "style"} or (
            tag == "div" and k == "style"
        ), (tag, k)
        if k == "href":
            u = urllib.parse.urlsplit(v or "")
            assert u.scheme == "https" and u.hostname in LINK_HOSTS, v
    assert [k for t, k, _ in p.attrs if t == "meta"] == ["charset", "name", "content"]


def test_self_contained_check_catches_unquoted_and_lookalike_links() -> None:
    for bad in ["<img src=x>", "<a href='https://huggingface.co.evil.test/'>",
                "<a href=https://evil.test/>", "<form action=x>", "<iframe>",
                '<meta http-equiv="refresh" content="0;url=https://evil.test">']:  # fmt: skip
        with pytest.raises(AssertionError):
            _assert_self_contained(f"<html><body>{bad}</body></html>")


def test_attribution_links_have_noopener(loop: report.Report) -> None:
    p = _Tags()
    p.feed(report.render_html(loop))
    links = [t for t, k, _ in p.attrs if t == "a" and k == "href"]
    rels = [v for t, k, v in p.attrs if t == "a" and k == "rel"]
    assert len(links) == 2 and rels == ["noopener noreferrer"] * 2


def test_real_pages_are_self_contained(loop: report.Report) -> None:
    _assert_self_contained(report.render_html(loop))
    _assert_self_contained(report.render_html(make("swe-smith-textfsm-r6")))


def test_non_object_message_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "user", "message": "hello"}\n', encoding="utf-8")
    assert main(["report", str(path), "--dir", str(REAL_DIR)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("report error:") and "not an object" in err


def test_unwritable_html_path_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "missing" / "r.html"
    rc = main(["report", "swe-agent-dvc-7497-r3061", "--dir", str(REAL_DIR), "--html", str(out)])
    assert rc == 2
    assert "report error: cannot write" in capsys.readouterr().err
