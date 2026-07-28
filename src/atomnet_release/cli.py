"""Command-line interface for bounded public-release operations."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from .completeness import audit_completeness
from .materialise import preflight_materialisation
from .validation import validate_release

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atomnet-release")
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate a release directory")
    validate.add_argument("release_root", type=Path)
    audit = subparsers.add_parser("audit-completeness", help="report missing declared artifacts")
    audit.add_argument("release_root", type=Path)
    materialise = subparsers.add_parser("materialise", help="preview bounded target materialisation")
    materialise.add_argument("--source", type=Path, required=True)
    materialise.add_argument("--output", type=Path, required=True)
    materialise.add_argument("--target", required=True)
    materialise.add_argument("--max-rows", type=int, required=True)
    materialise.add_argument("--private-source-root", type=Path)
    materialise.add_argument("--report", type=Path)
    materialise.add_argument("--execute", action="store_true", help="perform writes (default: dry-run)")
    materialise.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    if args.command == "validate":
        result = validate_release(args.release_root)
    elif args.command == "audit-completeness":
        result = audit_completeness(args.release_root)
    else:
        if args.execute:
            raise NotImplementedError("real-data materialisation is intentionally not implemented in v1.0")
        result, success = preflight_materialisation(
            source=args.source,
            output=args.output,
            target=args.target,
            max_rows=args.max_rows,
            private_source_root=args.private_source_root,
        )
        if args.report is not None:
            if args.report.exists() and not args.force:
                raise FileExistsError(f"refusing to overwrite {args.report}; pass --force")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(result, sort_keys=True))
        return 0 if success else 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
