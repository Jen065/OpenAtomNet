#!/usr/bin/env python3
"""Preview a bounded real-data target materialisation.

Execution is deliberately unavailable in specification v1.0; the command exists
to resolve and review scope without reading full datasets.
"""

from __future__ import annotations

from atomnet_release.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["materialise", *__import__("sys").argv[1:]]))
