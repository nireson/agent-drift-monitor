from __future__ import annotations

import json
import threading

from agent_drift_monitor.config import Config
from agent_drift_monitor.engine import Engine
from agent_drift_monitor.intervention import read_interventions
from agent_drift_monitor.models import Evaluation, Verdict
from agent_drift_monitor.notify import Notifier
from conftest import T0, FakeClock


class RecordingJudge:
    name = "fake"

    def __init__(self, verdict: Verdict = Verdict.ON_TASK, confidence: float = 0.9) -> None:
        self.verdict = verdict
        self.confidence = confidence
        self.prompts: list[str] = []
        self.threads: set[str] = set()
        self.lock = threading.Lock()
        self.fail = False

    def judge(self, prompt: str) -> Evaluation | None:
        assert isinstance(prompt, str)
        with self.lock:
            self.prompts.append(prompt)
            self.threads.add(threading.current_thread().name)
        if self.fail:
            return None
        return Evaluation(self.verdict, self.confidence, "because", nudge="get back to it")


def engine_with(cfg: Config, judge: RecordingJudge, clock: FakeClock, alerts: list) -> Engine:
    notifier = Notifier(cfg, sender=lambda t, m: alerts.append((t, m)), clock=clock)
    return Engine(cfg, judge=judge, notifier=notifier, clock=clock)


def make_agents(writer_factory, n: int) -> list:
    writers = []
    for i in range(n):
        w = writer_factory(f"/home/dev/proj{i}")
        w.user(f"goal {i}", T0)
        w.tool("Bash", {"command": "make"}, "ok", T0)
        writers.append(w)
    return writers


def test_judges_each_changed_agent_once(cfg, clock, writer_factory) -> None:
    writers = make_agents(writer_factory, 5)
    judge = RecordingJudge()
    eng = engine_with(cfg, judge, clock, [])
    eng.monitor.poll()
    results = eng.judge_pass()
    assert len(results) == 5 and len(judge.prompts) == 5
    assert all(a.last_eval and a.eval_signature for a in eng.monitor.agents.values())

    assert eng.judge_pass() == []  # unchanged => skipped
    writers[0].say("progress", T0 + 1)
    eng.monitor.poll()
    assert [r.agent.session_id for r in eng.judge_pass()] == [writers[0].session_id]


def test_failed_judgement_is_retried(cfg, clock, writer_factory) -> None:
    make_agents(writer_factory, 1)
    judge = RecordingJudge()
    judge.fail = True
    eng = engine_with(cfg, judge, clock, [])
    eng.monitor.poll()
    assert eng.judge_pass() == []
    judge.fail = False
    assert len(eng.judge_pass()) == 1


def test_actionable_verdict_alerts_and_records(cfg, clock, writer_factory) -> None:
    make_agents(writer_factory, 1)
    alerts: list = []
    eng = engine_with(cfg, RecordingJudge(Verdict.DRIFTING), clock, alerts)
    eng.monitor.poll()
    [result] = eng.judge_pass()
    assert result.alerted and result.intervention is not None
    assert alerts and "drifting" in alerts[0][0]
    assert read_interventions(cfg.interventions_file)[0]["nudge"] == "get back to it"


def test_low_confidence_is_not_acted_on(cfg, clock, writer_factory) -> None:
    make_agents(writer_factory, 1)
    alerts: list = []
    eng = engine_with(cfg, RecordingJudge(Verdict.STUCK, confidence=0.3), clock, alerts)
    eng.monitor.poll()
    [result] = eng.judge_pass()
    assert not result.alerted and result.intervention is None and alerts == []


def test_idle_agents_are_not_judged(cfg, writer_factory) -> None:
    clock = FakeClock(T0 + 10_000)
    w = writer_factory()
    w.user("goal", T0)
    w.say("all done", T0)
    judge = RecordingJudge()
    eng = engine_with(cfg, judge, clock, [])
    eng.monitor.poll()
    assert eng.judge_pass() == [] and judge.prompts == []


def test_judge_calls_run_concurrently(cfg, clock, writer_factory) -> None:
    cfg.judge_concurrency = 4
    make_agents(writer_factory, 8)
    barrier = threading.Barrier(4, timeout=5)

    class SlowJudge(RecordingJudge):
        def judge(self, prompt: str) -> Evaluation | None:
            barrier.wait()  # deadlocks (times out) unless 4 run at once
            return super().judge(prompt)

    judge = SlowJudge()
    eng = engine_with(cfg, judge, clock, [])
    eng.monitor.poll()
    assert len(eng.judge_pass()) == 8
    assert len(judge.threads) == 4


def test_write_status_snapshot(cfg, clock, writer_factory) -> None:
    make_agents(writer_factory, 2)
    eng = engine_with(cfg, RecordingJudge(), clock, [])
    eng.monitor.poll()
    eng.judge_pass()
    eng.write_status()
    snap = json.loads(cfg.status_file.read_text())
    assert snap["counts"] == {"active": 2}
    assert snap["agents"][0]["last_eval"]["verdict"] == "on_task"
    assert snap["judge"].startswith("fake")
