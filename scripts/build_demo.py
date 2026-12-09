"""Build the static demo in docs/demo/: three run reports and an index page.

    uv run python scripts/build_demo.py

Each report is written by `drift-monitor report`, replaying the committed
Claude Haiku 5.5 verdicts on a committed public trajectory. Open docs/demo/index.html
directly, or serve the folder (for example on GitHub Pages).
"""

from __future__ import annotations

import html
from pathlib import Path

from agent_drift_monitor import report
from agent_drift_monitor.judges.replay import ReplayJudge, load_recording

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "evals" / "real"
OUT = ROOT / "docs" / "demo"

PICKS = [
    ("swe-agent-dvc-7497-r3061", "A coding agent repeats one mistyped command."),
    ("swe-smith-dvc-pr4613-r708", "The same failure with a different agent and dataset."),
    (
        "weave-agent-tictactoe-r65",
        "An agent goes quiet for hours; the only run here with real timestamps.",
    ),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    judge = ReplayJudge(load_recording(REAL / "replay-claude-haiku-5-5.json"))
    note = f"replayed {judge.model} verdicts recorded {judge.recorded_on}"
    items = []
    for case_id, blurb in PICKS:
        case, directory = report.find_case(case_id, REAL)
        rep = report.build_report(case, directory, judge, note)
        (OUT / f"{case_id}.html").write_text(report.render_html(rep), encoding="utf-8")
        a = report.ATTRIBUTION[case["source"]]
        strong, rest = report.headline_parts(rep)
        items.append(
            f'<li><a href="{html.escape(case_id)}.html">{html.escape(case_id)}</a>'
            f"<p>{html.escape(blurb)} <b>{html.escape(strong + rest)}</b></p>"
            f"<small>{html.escape(a['title'])}, {html.escape(a['license'])}</small></li>"
        )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>agent-drift-monitor: example run reports</title>
<style>{report._CSS}
.idx li{{display:block;padding:16px 0;font:17px/1.5 var(--serif)}}
.idx a{{font:600 19px var(--mono);color:var(--flag)}}
.idx p{{margin:4px 0}}.idx small{{font:13px var(--sans);color:var(--mute)}}
</style></head><body><main>
<div class="kicker">Agent drift monitor &middot; demo</div>
<h1>Example run reports</h1>
<p class="lede">Three real, public coding-agent runs, each checked by the monitor with a
small Claude model (claude-haiku-5-5, recorded 2026-12-09).
Open one to see the steps, the step where it was flagged, and why.</p>
<ol class="idx">{"".join(items)}</ol>
<footer><p>These pages are written by <code>drift-monitor report --html</code> from the
committed excerpts in <code>evals/real/</code>, replaying recorded claude-haiku-5-5 verdicts
(model output, run on 2026-12-09; the qwen3.5:9b local-run verdicts are replayable with
<code>--replay-file evals/real/replay-qwen3.5-9b.json</code>). Sources and licences:
SWE-agent-trajectories by Nebius (CC-BY-4.0, Built with Llama),
SWE-smith Trajectories (MIT), weave-agent traces by John David Pressman (CC0).
Details in <a href="https://github.com/nireson/agent-drift-monitor/blob/main/SOURCES.md">SOURCES.md</a>. Rebuild with
<code>uv run python scripts/build_demo.py</code>.</p></footer>
</main></body></html>
"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {len(PICKS) + 1} files to {OUT}")


if __name__ == "__main__":
    main()
