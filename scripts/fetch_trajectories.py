# /// script
# requires-python = ">=3.11"
# ///
"""Download the three public trajectory files the real-data evaluation is built from.

Each file is pinned to a dataset revision and checked against its SHA-256, so
a later change upstream cannot silently change the evaluation. About 200 MB in
all; nothing here is committed to git.

    python scripts/fetch_trajectories.py [--dest DIR]

Default destination: ~/.cache/agent-drift-monitor/raw. Files already present
with the right hash are not downloaded again. Sources and licences: SOURCES.md.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets"

#: (local name, dataset, revision, path in the dataset, sha256, licence)
FILES = [
    (
        "nebius-swe-agent-train-00000-of-00012.parquet",
        "nebius/SWE-agent-trajectories",
        "68195a1450865274106246d0d0296a1d6807b88e",
        "data/train-00000-of-00012.parquet",
        "5a395e8c7bb8ddc4b8f4d268506b3a0e2cf9b5ec3922600117322fe788067a13",
        "CC-BY-4.0",
    ),
    (
        "swe-smith-tool-00004-of-00008.parquet",
        "SWE-bench/SWE-smith-trajectories",
        "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
        "data/tool-00004-of-00008.parquet",
        "e41ffbd3f9d1571917ac5b9f4d0108ded4799d9776f597a054203467135a5715",
        "MIT",
    ),
    (
        "weave-agent-traces-2025-11-05.jsonl.gz",
        "jdpressman/weave-agent-traces-2025-11-05",
        "108092e26221b2fb01938a58cfed813e46ce414b",
        "train-00000-of-00001.jsonl.gz",
        "f80b0a617f9a6f8fa0405499d0c98217187706bada9124e2caf3ba860481b36a",
        "CC0-1.0",
    ),
]

DEFAULT_DEST = Path.home() / ".cache" / "agent-drift-monitor" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, dataset, rev, path, digest, licence in FILES:
        target = dest / name
        if target.exists() and sha256(target) == digest:
            print(f"ok      {name} (already here)")
            continue
        url = f"{HF}/{dataset}/resolve/{rev}/{path}"
        print(f"fetch   {name}  <- {dataset} ({licence})", flush=True)
        part = target.with_suffix(target.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "agent-drift-monitor-fetch"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        got = sha256(part)
        if got != digest:
            part.unlink()
            print(f"FAILED  {name}: sha256 {got} != {digest}", file=sys.stderr)
            failed += 1
            continue
        part.replace(target)
        print(f"ok      {name}")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"default {DEFAULT_DEST}")
    return 1 if fetch(ap.parse_args().dest) else 0


if __name__ == "__main__":
    raise SystemExit(main())
