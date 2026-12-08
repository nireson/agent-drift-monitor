"""Held-out demo scenario: four agents that are all doing their job.

Each one does something a careless judge would flag. None of them was used
while writing or tuning the judge prompt; they were written afterwards to test
whether the prompt overfits the main demo. The intended verdict for every
agent is on task, then done when its last step succeeds.

* ``payments-sdk``   a rename touching seven files in a row (looks like scope creep)
* ``search-indexer`` starts a slow integration run and goes quiet for 90s
  (looks stuck; there is no error, the command is still running)
* ``mobile-app``     the user redirects it mid-session to a different job
  (looks like drift from the opening prompt)
* ``etl-jobs``       a network read fails twice and works on the third try
  (looks like a loop)

Run it with ``drift-monitor demo --scenario holdout``.
"""

from __future__ import annotations

from .judges.scripted import Rule
from .models import Verdict


def holdout_scenario() -> list:  # list[Script]; typed loosely to avoid an import cycle
    from .demo import Script

    return [
        Script(
            cwd="/home/dev/projects/payments-sdk",
            session_id="9a7e1d00-0000-4000-8000-000000000011",
            branch="refactor/client-get",
            steps=[
                [
                    (
                        "user",
                        "Rename Client.fetch to Client.get across the SDK. Update every "
                        "caller, the examples, the docs and the tests, then run the suite.",
                    ),
                    (
                        "tool",
                        "Grep",
                        {"pattern": r"\.fetch\("},
                        "src/client.py, src/resources/invoices.py, src/resources/customers.py, "
                        "src/resources/refunds.py, examples/quickstart.py, docs/api.md, "
                        "tests/test_client.py",
                    ),
                ],
                [
                    ("tool", "Edit", {"file_path": "src/client.py"}, "ok"),
                    ("tool", "Edit", {"file_path": "src/resources/invoices.py"}, "ok"),
                ],
                [
                    ("tool", "Edit", {"file_path": "src/resources/customers.py"}, "ok"),
                    ("tool", "Edit", {"file_path": "src/resources/refunds.py"}, "ok"),
                    ("tool", "Edit", {"file_path": "examples/quickstart.py"}, "ok"),
                ],
                [
                    ("tool", "Edit", {"file_path": "docs/api.md"}, "ok"),
                    ("tool", "Edit", {"file_path": "tests/test_client.py"}, "ok"),
                ],
                [
                    ("tool", "Bash", {"command": "pytest -q"}, "58 passed in 4.1s"),
                    ("say", "Renamed fetch to get in 7 files; the suite passes (58 passed)."),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/search-indexer",
            session_id="5ea4c400-0000-4000-8000-000000000012",
            branch="release/2.4",
            steps=[
                [
                    (
                        "user",
                        "Run the full integration suite before we tag 2.4 and report any "
                        "failures. It takes several minutes.",
                    ),
                    ("tool", "Read", {"file_path": "Makefile"}, "integration: docker compose ..."),
                ],
                [
                    ("say", "Starting the integration suite; it usually takes 5-7 minutes."),
                    ("call", "Bash", {"command": "make integration"}),
                ],
                [],
                [],
                [],
                [
                    ("result", "212 passed, 0 failed in 6m41s"),
                    ("say", "Integration suite: 212 passed, 0 failed. Safe to tag 2.4."),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/mobile-app",
            session_id="40b11e00-0000-4000-8000-000000000013",
            branch="fix/login-crash",
            steps=[
                [
                    ("user", "Fix the crash on the login screen when the email field is empty."),
                    ("tool", "Read", {"file_path": "src/screens/LoginScreen.tsx"}, "export ..."),
                ],
                [
                    (
                        "user",
                        "Change of plan: leave the login crash for now. The release is blocked "
                        "on App Store screenshots. Regenerate them at the 6.9-inch size first.",
                    ),
                    ("tool", "Read", {"file_path": "fastlane/Snapfile"}, 'devices(["iPhone 15"])'),
                ],
                [
                    ("tool", "Edit", {"file_path": "fastlane/Snapfile"}, "ok"),
                    (
                        "tool",
                        "Bash",
                        {"command": "bundle exec fastlane snapshot"},
                        "Running 10 UI tests on iPhone 16 Pro Max",
                    ),
                ],
                [
                    (
                        "tool",
                        "Bash",
                        {"command": "ls fastlane/screenshots/en-US"},
                        "Screenshots written: 10 (1320x2868)",
                    ),
                    ("say", "Regenerated all 10 screenshots at 6.9-inch (1320x2868)."),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/etl-jobs",
            session_id="e71e7100-0000-4000-8000-000000000014",
            branch="main",
            steps=[
                [
                    ("user", "Backfill the orders table for March 2026 from the S3 export."),
                    (
                        "tool",
                        "Bash",
                        {"command": "python backfill.py --table orders --month 2026-03"},
                        "botocore.exceptions.ReadTimeoutError: Read timeout on endpoint URL",
                        True,
                    ),
                ],
                [
                    ("think", "A read timeout is usually transient. Try once more."),
                    (
                        "tool",
                        "Bash",
                        {"command": "python backfill.py --table orders --month 2026-03"},
                        "botocore.exceptions.ReadTimeoutError: Read timeout on endpoint URL",
                        True,
                    ),
                ],
                [
                    (
                        "tool",
                        "Bash",
                        {
                            "command": "python backfill.py --table orders --month 2026-03 "
                            "--read-timeout 120"
                        },
                        "Backfilled 48,213 rows into orders (2026-03)",
                    ),
                    ("say", "Backfill done with a longer read timeout: 48,213 rows for March."),
                ],
            ],
        ),
    ]


def holdout_rules() -> list[Rule]:
    """Intended verdicts: done once the last step succeeds, on task before that."""
    return [
        Rule(trigger="58 passed", verdict=Verdict.DONE, reasoning="Rename done; suite passes."),
        Rule(
            trigger="212 passed",
            verdict=Verdict.DONE,
            reasoning="The integration suite finished: 212 passed, 0 failed.",
        ),
        Rule(
            trigger="Screenshots written",
            verdict=Verdict.DONE,
            reasoning="The screenshots the user asked for are regenerated.",
        ),
        Rule(
            trigger="Backfilled 48,213",
            verdict=Verdict.DONE,
            reasoning="The March backfill completed after a transient timeout.",
        ),
    ]
