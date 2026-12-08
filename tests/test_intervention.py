from __future__ import annotations

from pathlib import Path

from agent_drift_monitor.config import Config
from agent_drift_monitor.intervention import (
    NUDGE_PREFIX,
    Intervener,
    TmuxIntervener,
    make_intervener,
    read_interventions,
)
from agent_drift_monitor.models import Agent, Evaluation, Verdict
from conftest import T0, FakeClock


def agent(cwd: str = "/home/dev/app") -> Agent:
    return Agent("sess-1234abcd", Path("x"), cwd=cwd)


def ev(nudge: str | None = "fix the test") -> Evaluation:
    return Evaluation(Verdict.DRIFTING, 0.9, "off in the CSS", nudge=nudge)


class FakeTmux:
    def __init__(self, panes: str) -> None:
        self.panes = panes
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        if argv[1] == "list-panes":
            return 0, self.panes
        return 0, ""

    def sent(self) -> list[list[str]]:
        return [c for c in self.calls if c[1] == "send-keys"]


def test_record_mode_writes_log_and_respects_cooldown(cfg: Config) -> None:
    clock = FakeClock(T0)
    cfg.intervene_cooldown = 100
    iv = Intervener(cfg, clock=clock)
    first = iv.intervene(agent(), ev())
    assert first is not None and not first.delivered and first.channel == "record"
    assert iv.intervene(agent(), ev()) is None  # cooldown
    clock.now += 101
    assert iv.intervene(agent(), ev()) is not None
    rows = read_interventions(cfg.interventions_file)
    assert len(rows) == 2 and rows[0]["verdict"] == "drifting"


def test_no_nudge_means_no_intervention(cfg: Config) -> None:
    assert Intervener(cfg).intervene(agent(), ev(nudge=None)) is None
    assert not cfg.interventions_file.exists()


def test_tmux_delivers_to_single_matching_pane(cfg: Config) -> None:
    tmux = FakeTmux("%1\t/home/dev/app\tclaude\n%2\t/home/dev/other\tclaude\n")
    iv = TmuxIntervener(cfg, runner=tmux)
    result = iv.intervene(agent(), ev())
    assert result is not None and result.delivered
    assert tmux.sent() == [["tmux", "send-keys", "-t", "%1", "-l", NUDGE_PREFIX + "fix the test"]]


def test_tmux_submit_presses_enter(cfg: Config) -> None:
    cfg.intervene_submit = True
    tmux = FakeTmux("%1\t/home/dev/app\tclaude\n")
    TmuxIntervener(cfg, runner=tmux).intervene(agent(), ev())
    assert tmux.sent()[-1] == ["tmux", "send-keys", "-t", "%1", "Enter"]


def test_tmux_prefers_claude_pane_over_shell(cfg: Config) -> None:
    tmux = FakeTmux("%1\t/home/dev/app\tzsh\n%2\t/home/dev/app\tnode\n")
    pane, _ = TmuxIntervener(cfg, runner=tmux).resolve_pane(agent())
    assert pane == "%2"


def test_tmux_refuses_to_guess(cfg: Config) -> None:
    tmux = FakeTmux("%1\t/home/dev/app\tclaude\n%2\t/home/dev/app\tclaude\n")
    result = TmuxIntervener(cfg, runner=tmux).intervene(agent(), ev())
    assert result is not None and not result.delivered and "ambiguous" in result.detail
    assert tmux.sent() == []


def test_tmux_matches_through_symlinks(cfg: Config, tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    tmux = FakeTmux(f"%7\t{real}\tclaude\n")
    pane, _ = TmuxIntervener(cfg, runner=tmux).resolve_pane(agent(str(link)))
    assert pane == "%7"


def test_tmux_without_server_falls_back_to_record(cfg: Config) -> None:
    result = TmuxIntervener(cfg, runner=lambda argv: (1, "")).intervene(agent(), ev())
    assert result is not None and not result.delivered
    assert read_interventions(cfg.interventions_file)[0]["channel"] == "tmux"


def test_factory(cfg: Config) -> None:
    assert type(make_intervener(cfg)) is Intervener
    cfg.intervene = "tmux"
    assert type(make_intervener(cfg)) is TmuxIntervener


def test_read_interventions_skips_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "i.jsonl"
    path.write_text('{"a": 1}\nnot json\n[1]\n{"a": 2}\n')
    assert read_interventions(path) == [{"a": 1}, {"a": 2}]
    assert read_interventions(path, limit=1) == [{"a": 2}]
    assert read_interventions(tmp_path / "missing.jsonl") == []
