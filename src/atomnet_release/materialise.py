"""Bounded, read-only manifest preflight for one target."""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .contracts import ContractError
from .manifests import validate_row

_INTEGER = re.compile(r"0|-?[1-9][0-9]*")
_NULLABLE_PATH_FIELDS = ("receptor_path", "ligand_path", "docked_pose_path", "voxel_path")


def _coerce_tsv_row(row: Mapping[str, str | None]) -> dict[str, Any]:
    result: dict[str, Any] = dict(row)
    label = result.get("activity_label")
    if isinstance(label, str) and _INTEGER.fullmatch(label):
        result["activity_label"] = int(label)
    source_row_id = result.get("source_row_id")
    if isinstance(source_row_id, str) and _INTEGER.fullmatch(source_row_id):
        result["source_row_id"] = int(source_row_id)
    for field in _NULLABLE_PATH_FIELDS:
        if result.get(field) == "":
            result[field] = None
    return result


def iter_manifest_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (one-based data-row number, row) without buffering the manifest."""
    name = path.name.lower()
    if name.endswith(".jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise ContractError(f"{path}:{line_number}: blank rows are forbidden")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ContractError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ContractError(f"{path}:{line_number}: row must be a JSON object")
                yield line_number, row
        return
    if name.endswith(".tsv") or name.endswith(".tsv.gz"):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, mode="rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None:
                raise ContractError(f"{path}: TSV header is missing")
            if None in reader.fieldnames or any(not field for field in reader.fieldnames):
                raise ContractError(f"{path}: TSV header contains an empty field name")
            for row_number, row in enumerate(reader, 1):
                if None in row:
                    raise ContractError(f"{path}: data row {row_number} has too many fields")
                yield row_number, _coerce_tsv_row(row)
        return
    raise ContractError("source format must be .jsonl, .tsv, or .tsv.gz")


def _planned_path(target: str, category: str, public_path: str) -> str:
    return str(PurePosixPath("targets", target, category, PurePosixPath(public_path).name))


def _file_reference(
    public_path: str,
    *,
    private_source_root: Path | None,
) -> dict[str, Any]:
    reference: dict[str, Any] = {
        "public_path": public_path,
        "existence": "not_checked",
    }
    if private_source_root is not None:
        candidate = private_source_root / public_path
        reference["existence"] = "present" if candidate.is_file() else "missing"
    return reference


def _failure(line: int | None, message: str, row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"error": message}
    if line is not None:
        result["row_number"] = line
    if row is not None and isinstance(row.get("release_row_id"), str):
        result["release_row_id"] = row["release_row_id"]
    return result


def preflight_materialisation(
    *,
    source: Path,
    output: Path,
    target: str,
    max_rows: int,
    private_source_root: Path | None = None,
) -> tuple[dict[str, Any], bool]:
    """Return a JSON-compatible summary and whether the preflight succeeded."""
    summary: dict[str, Any] = {
        "dry_run": True,
        "source_manifest": str(source),
        "planned_output_root": str(output),
        "requested_target": target,
        "max_rows": max_rows,
        "rows_examined": 0,
        "matching_rows_found": 0,
        "rows_selected": 0,
        "validation_failures": [],
        "unresolved_provenance_count": 0,
        "referenced_receptor_files": [],
        "referenced_docked_ligand_files": [],
        "planned_output_relative_paths": [],
    }
    failures: list[dict[str, Any]] = summary["validation_failures"]
    if max_rows <= 0:
        failures.append(_failure(None, "--max-rows must be positive"))
        return summary, False
    if not source.exists():
        failures.append(_failure(None, f"source manifest does not exist: {source}"))
        return summary, False
    if not source.is_file():
        failures.append(_failure(None, f"source must be a regular file: {source}"))
        return summary, False

    seen_ids: dict[str, tuple[int, str]] = {}
    try:
        for row_number, row in iter_manifest_rows(source):
            summary["rows_examined"] += 1
            target_id = row.get("target_id")
            gp = row.get("gp")
            if target_id not in (None, "") and gp not in (None, "") and target_id != gp:
                failures.append(
                    _failure(
                        row_number,
                        f"target_id {target_id!r} disagrees with gp {gp!r}",
                        row,
                    )
                )
                return summary, False

            identifier = row.get("release_row_id")
            if isinstance(identifier, str) and identifier:
                payload = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                if identifier in seen_ids:
                    first_row, first_payload = seen_ids[identifier]
                    detail = (
                        "non-identical rows" if payload != first_payload else "duplicate rows"
                    )
                    failures.append(
                        _failure(
                            row_number,
                            f"duplicate release_row_id first seen at row {first_row} ({detail})",
                            row,
                        )
                    )
                    return summary, False
                seen_ids[identifier] = (row_number, payload)

            row_matches = target_id == target or (
                target_id in (None, "") and gp == target
            )
            try:
                validate_row(row)
            except (ContractError, TypeError, ValueError) as exc:
                failures.append(_failure(row_number, str(exc), row))
                if row_matches:
                    summary["matching_rows_found"] += 1
                    summary["rows_selected"] += 1
                    return summary, False
                continue

            if not row_matches:
                continue
            summary["matching_rows_found"] += 1
            summary["rows_selected"] += 1
            if (
                row["negative_source"] == "unknown_negative_source"
                or row["pose_policy"] == "unknown"
            ):
                summary["unresolved_provenance_count"] += 1

            receptor_path = row.get("receptor_path")
            if receptor_path is not None:
                summary["referenced_receptor_files"].append(
                    {
                        "release_row_id": row["release_row_id"],
                        **_file_reference(
                            receptor_path, private_source_root=private_source_root
                        ),
                    }
                )
                summary["planned_output_relative_paths"].append(
                    _planned_path(target, "receptors", receptor_path)
                )
            docked_path = row.get("docked_pose_path")
            if docked_path is not None:
                summary["referenced_docked_ligand_files"].append(
                    {
                        "release_row_id": row["release_row_id"],
                        **_file_reference(
                            docked_path, private_source_root=private_source_root
                        ),
                    }
                )
                summary["planned_output_relative_paths"].append(
                    _planned_path(target, "docked_ligands", docked_path)
                )
            if summary["rows_selected"] == max_rows:
                break
    except (ContractError, OSError, UnicodeError, csv.Error) as exc:
        failures.append(_failure(summary["rows_examined"] or None, str(exc)))
        return summary, False

    if summary["matching_rows_found"] == 0:
        failures.append(_failure(None, f"no rows match target {target!r}"))
        return summary, False
    return summary, not failures
