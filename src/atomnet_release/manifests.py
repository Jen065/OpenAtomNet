"""Read, validate, and write row manifests."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from .contracts import (
    ContractError,
    validate_negative_source,
    validate_pose_policy,
    validate_qc_status,
)
from .ids import reject_collisions, release_row_id
from .paths import normalize_release_path

PATH_FIELDS = ("receptor_path", "ligand_path", "docked_pose_path", "voxel_path")
REQUIRED_FIELDS = (
    "release_row_id",
    "dataset_id",
    "source_block",
    "source_row_id",
    "pair_id",
    "compound_id",
    "target_id",
    "gp",
    "activity_label",
    "negative_source",
    "pose_policy",
    "pose_qc_status",
    "voxelisation_qc_status",
)
OPTIONAL_FIELDS = PATH_FIELDS
ALLOWED_FIELDS = frozenset((*REQUIRED_FIELDS, *OPTIONAL_FIELDS))


def adapt_source_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Map explicitly supported source aliases into canonical public names."""
    adapted = dict(row)
    if "source_row_id" not in adapted and "row_i" in adapted:
        adapted["source_row_id"] = adapted.pop("row_i")
    if "activity_label" not in adapted and "label" in adapted:
        adapted["activity_label"] = adapted.pop("label")
    return adapted


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ContractError(f"{path}:{line_number}: blank rows are forbidden")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"{path}:{line_number}: row must be a JSON object")
            yield value


def validate_row(row: Mapping[str, Any]) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ContractError(f"row is missing required fields: {missing}")
    extra = sorted(set(row) - ALLOWED_FIELDS)
    if extra:
        raise ContractError(f"row contains undeclared fields: {extra}")
    if not isinstance(row["source_row_id"], (str, int)) or isinstance(row["source_row_id"], bool):
        raise ContractError("source_row_id must be a string or integer")
    if row["source_row_id"] == "":
        raise ContractError("source_row_id must not be empty")
    for field in (
        "release_row_id",
        "dataset_id",
        "source_block",
        "pair_id",
        "compound_id",
        "target_id",
        "gp",
    ):
        if not isinstance(row[field], str) or not row[field]:
            raise ContractError(f"{field} must be a non-empty string")
    if row["target_id"] != row["gp"]:
        raise ContractError(
            f"target_id {row['target_id']!r} disagrees with gp {row['gp']!r}"
        )
    expected_id = release_row_id(
        row["dataset_id"], row["source_block"], row["source_row_id"]
    )
    if row["release_row_id"] != expected_id:
        raise ContractError(
            f"release_row_id does not match dataset/source identity; expected {expected_id}"
        )
    validate_negative_source(row["negative_source"], row["activity_label"])
    validate_pose_policy(row["pose_policy"])
    validate_qc_status(row["pose_qc_status"], "pose_qc_status")
    validate_qc_status(
        row["voxelisation_qc_status"], "voxelisation_qc_status"
    )
    for field in PATH_FIELDS:
        value = row.get(field)
        if value is not None:
            normalize_release_path(value)


def load_and_validate_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    for row in rows:
        validate_row(row)
    reject_collisions(rows)
    keys = [
        (row["source_row_id"], row["gp"], row["activity_label"]) for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ContractError("duplicate (source_row_id, gp, activity_label) alignment keys")
    return rows


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path, *, force: bool = False) -> int:
    materialized = [dict(row) for row in rows]
    for row in materialized:
        validate_row(row)
    reject_collisions(materialized)
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {path}; pass --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in materialized:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return len(materialized)
