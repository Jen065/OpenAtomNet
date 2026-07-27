#!/usr/bin/env python3
"""Materialize immutable class-aware chemistry tables for old AtomNet training."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from training_chemistry_contracts import (
    EXPECTED_OLD_COUNTS,
    EXPECTED_SAMPLE_SHA256,
    ROW_META_REQUIRED_COLUMNS,
    SOURCE_REQUIRED_COLUMNS,
    atomic_write_json,
    atomic_write_tsv,
    build_old_training_chemistry,
    chemistry_policy,
    environment_report,
    refuse_nonempty_output,
    sha256_file,
    validate_input_path,
)

REQUIRED_OUTPUT_FILES = (
    "old_training_chemistry_audit.tsv",
    "old_active_reference_compounds.tsv",
    "old_pmd_reference_compounds.tsv",
    "old_pmd_assignment_provenance.tsv",
    "old_training_gp_availability.tsv",
    "old_training_missing_structures.tsv",
    "old_pmd_multiplicity_summary.tsv",
    "resolved_old_chemistry_policy.json",
    "input_hashes.json",
    "environment.json",
    "run_summary.json",
)


def validate_completion_contract(
    artifact_dir: Path,
    expected_counts: Mapping[str, int] = EXPECTED_OLD_COUNTS,
) -> dict[str, object]:
    """Validate the narrow wrapper-level completion contract."""
    missing = sorted(
        name for name in REQUIRED_OUTPUT_FILES if not (artifact_dir / name).is_file()
    )
    if missing:
        raise ValueError(f"missing required chemistry artifacts: {missing}")
    summary = json.loads(
        (artifact_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    expected_status = {
        "status": "PASS",
        "technical_status": "COMPLETE",
        "chemistry_status": "PASS",
    }
    for key, expected in expected_status.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"run_summary {key} mismatch: {summary.get(key)!r} != {expected!r}"
            )
    counts = summary.get("counts", {})
    for key in (
        "total_rows",
        "positive_rows",
        "negative_rows",
        "negative_missing_structures",
        "negative_parse_failures",
        "negative_conflicting_zinc_ids",
        "negative_unresolved_rows",
    ):
        expected = int(expected_counts[key])
        if counts.get(key) != expected:
            raise ValueError(
                f"run_summary count {key} mismatch: {counts.get(key)!r} != {expected}"
            )
    expected_top = {
        "n_active_reference_compounds": int(
            expected_counts["positive_unique_canonical_structures"]
        ),
        "n_pmd_reference_compounds": int(
            expected_counts["negative_unique_canonical_decoy_structures"]
        ),
        "n_assignment_provenance_rows": int(expected_counts["negative_rows"]),
    }
    for key, expected in expected_top.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"run_summary {key} mismatch: {summary.get(key)!r} != {expected}"
            )
    return summary


def materialize(
    sample_index_path: Path,
    row_meta_path: Path,
    meta_json_path: Path,
    output_dir: Path,
    expected_sample_sha256: str = EXPECTED_SAMPLE_SHA256,
    expected_counts: Mapping[str, int] = EXPECTED_OLD_COUNTS,
) -> dict[str, object]:
    sample_index_path = sample_index_path.expanduser()
    row_meta_path = row_meta_path.expanduser()
    meta_json_path = meta_json_path.expanduser()
    output_dir = output_dir.expanduser()
    input_hashes = {
        "sample_index": {
            "path": str(sample_index_path.resolve()),
            "sha256": validate_input_path(
                sample_index_path,
                "sample index",
                expected_sha256=expected_sample_sha256,
            ),
        },
        "row_meta": {
            "path": str(row_meta_path.resolve()),
            "sha256": validate_input_path(row_meta_path, "row metadata"),
        },
        "meta_json": {
            "path": str(meta_json_path.resolve()),
            "sha256": validate_input_path(meta_json_path, "dataset meta.json"),
        },
        "implementation": {
            "materializer_path": str(Path(__file__).resolve()),
            "materializer_sha256": sha256_file(Path(__file__).resolve()),
            "contract_path": str(
                Path(__file__).with_name("training_chemistry_contracts.py").resolve()
            ),
            "contract_sha256": sha256_file(
                Path(__file__).with_name("training_chemistry_contracts.py").resolve()
            ),
        },
    }
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
    if int(meta.get("n_samples", -1)) != expected_counts["total_rows"]:
        raise ValueError(f"meta.json n_samples mismatch: {meta.get('n_samples')}")
    expected_labels = {
        "0": expected_counts["negative_rows"],
        "1": expected_counts["positive_rows"],
    }
    if {str(k): int(v) for k, v in meta.get("label_counts", {}).items()} != expected_labels:
        raise ValueError(f"meta.json label_counts mismatch: {meta.get('label_counts')}")
    declared_source = Path(str(meta.get("source_sample_index", "")))
    declared_row_meta = Path(str(meta.get("row_meta_parquet", "")))
    if declared_source.resolve() != sample_index_path.resolve():
        raise ValueError("meta.json source_sample_index does not match CLI input")
    if declared_row_meta.resolve() != row_meta_path.resolve():
        raise ValueError("meta.json row_meta_parquet does not match CLI input")

    # Validate the final destination before expensive scientific construction,
    # but do not create it until every table has passed its complete contract.
    refuse_nonempty_output(output_dir)
    sample = pd.read_parquet(sample_index_path, columns=list(SOURCE_REQUIRED_COLUMNS))
    row_meta = pd.read_parquet(row_meta_path, columns=list(ROW_META_REQUIRED_COLUMNS))
    tables = build_old_training_chemistry(
        sample, row_meta, expected_counts=expected_counts
    )
    environment = environment_report()
    policy = chemistry_policy(environment["rdkit_version"])

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging.", dir=output_dir.parent
        )
    )
    outputs = {
        "old_training_chemistry_audit.tsv": tables["audit"],
        "old_active_reference_compounds.tsv": tables["active_reference"],
        "old_pmd_reference_compounds.tsv": tables["pmd_reference"],
        "old_pmd_assignment_provenance.tsv": tables["provenance"],
        "old_training_gp_availability.tsv": tables["availability"],
        "old_training_missing_structures.tsv": tables["missing"],
        "old_pmd_multiplicity_summary.tsv": tables["multiplicity_summary"],
    }
    try:
        for name, frame in outputs.items():
            atomic_write_tsv(frame, staging_dir / name)
        atomic_write_json(
            policy, staging_dir / "resolved_old_chemistry_policy.json"
        )
        atomic_write_json(input_hashes, staging_dir / "input_hashes.json")
        atomic_write_json(environment, staging_dir / "environment.json")

        output_hashes = {
            name: sha256_file(staging_dir / name)
            for name in (
                *outputs.keys(),
                "resolved_old_chemistry_policy.json",
                "input_hashes.json",
                "environment.json",
            )
        }
        summary: dict[str, object] = {
            "status": "PASS",
            "technical_status": "COMPLETE",
            "chemistry_status": "PASS",
            "counts": tables["counts"],
            "n_active_reference_compounds": len(tables["active_reference"]),
            "n_pmd_reference_compounds": len(tables["pmd_reference"]),
            "n_assignment_provenance_rows": len(tables["provenance"]),
            "n_gp": len(tables["availability"]),
            "output_hashes": output_hashes,
        }
        # Written last inside staging: this is the completion record.
        atomic_write_json(summary, staging_dir / "run_summary.json")
        refuse_nonempty_output(output_dir)
        os.replace(staging_dir, output_dir)
        return summary
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize immutable, class-aware old-training chemistry tables. "
            "This command never reads voxel memmaps and never generates fingerprints."
        )
    )
    parser.add_argument("--sample-index", required=True, type=Path)
    parser.add_argument("--row-meta", required=True, type=Path)
    parser.add_argument("--meta-json", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expected-sample-sha256",
        default=EXPECTED_SAMPLE_SHA256,
        help="Required SHA256 for the immutable pre-voxel sample index",
    )
    args = parser.parse_args(argv)
    try:
        summary = materialize(
            args.sample_index,
            args.row_meta,
            args.meta_json,
            args.out,
            args.expected_sample_sha256,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
