#!/usr/bin/env python3
"""Emit a completeness report for a release directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atomnet_release.completeness import audit_completeness


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("release_root", type=Path)
    args = parser.parse_args()
    report = audit_completeness(args.release_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
