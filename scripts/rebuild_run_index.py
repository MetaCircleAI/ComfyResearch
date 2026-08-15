#!/usr/bin/env python3
"""Rebuild ``data/runs/index.db`` from the on-disk ``run-*/run.json`` files.

Thin CLI wrapper around
``comfy_research.engine.runs.run_index.rebuild_index()``. The server already
self-heals a missing, corrupt, or undercounted index at startup (see
``comfy_research/main.py``'s lifespan), so this script is for cases outside
that path: forcing a rebuild without restarting the server, or running it
from a script or CI step.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comfy_research.engine.runs.run_index import rebuild_index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    count = rebuild_index()
    print(f"Rebuilt data/runs/index.db from {count} run.json file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
