#!/usr/bin/env python3
"""Build a validated public JSONL manifest from a JSONL source."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from atomnet_release.ids import release_row_id
from atomnet_release.manifests import adapt_source_row, read_jsonl, write_jsonl


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("source", type=Path)
    result.add_argument("output", type=Path)
    result.add_argument("--force", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO)
    rows = [adapt_source_row(row) for row in read_jsonl(args.source)]
    for row in rows:
        generated = release_row_id(
            row["dataset_id"], row["source_block"], row["source_row_id"]
        )
        existing = row.setdefault("release_row_id", generated)
        if existing != generated:
            raise ValueError(
                "release_row_id disagrees with dataset_id/source_block/source_row_id "
                f"for source_row_id={row['source_row_id']!r}"
            )
    written = write_jsonl(rows, args.output, force=args.force)
    logging.info("wrote %d of %d input rows (zero drops)", written, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
