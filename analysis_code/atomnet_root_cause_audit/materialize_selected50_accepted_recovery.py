#!/usr/bin/env python3
"""Freeze production accepted recovery evidence from broad Phase 2A inventories."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from atomnet_root_cause_audit import materialize_selected50_accepted_recovery


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize deterministic, fail-closed selected50 accepted recovery "
            "tables without modifying the candidate inventories."
        )
    )
    parser.add_argument("manifest", type=Path, help="Frozen selected50 manifest")
    parser.add_argument(
        "candidate_dir",
        type=Path,
        help="Phase 2A directory containing candidate inventories and search summary",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory for new accepted-evidence artifacts",
    )
    args = parser.parse_args(argv)
    try:
        summary = materialize_selected50_accepted_recovery(
            args.manifest, args.candidate_dir, args.output_dir, Path(__file__)
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"},
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps({"status": "PASS", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
