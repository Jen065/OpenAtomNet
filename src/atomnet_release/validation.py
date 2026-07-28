"""Release validation entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import ContractError
from .manifests import load_and_validate_rows

METADATA_REQUIRED_FIELDS = frozenset(
    {"specification_version", "dataset_id", "description", "row_count", "label_counts"}
)
METADATA_OPTIONAL_FIELDS = frozenset(
    {
        "target_count",
        "is_held_out_test",
        "selection_scope",
        "is_post_hoc_diagnostic",
        "is_unbiased_external_benchmark",
    }
)
METADATA_FIELDS = METADATA_REQUIRED_FIELDS | METADATA_OPTIONAL_FIELDS
FROZEN_DATASETS = {
    "fixed_selected50": {
        "row_count": 90968,
        "positive": 2700,
        "negative": 88268,
        "target_count": 50,
    },
    "old_training": {
        "row_count": 652364,
        "positive": 21044,
        "negative": 631320,
    },
    "active_inactive_expanded": {
        "row_count": 1004804,
        "positive": 192335,
        "negative": 812469,
    },
}


def _non_negative_integer(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ContractError(f"{field} must be a non-negative integer")
    return value


def validate_dataset_metadata(metadata: Any) -> None:
    if not isinstance(metadata, dict):
        raise ContractError("dataset metadata must be an object")
    missing = sorted(METADATA_REQUIRED_FIELDS - set(metadata))
    if missing:
        raise ContractError(f"dataset metadata is missing required fields: {missing}")
    extra = sorted(set(metadata) - METADATA_FIELDS)
    if extra:
        raise ContractError(f"dataset metadata contains undeclared fields: {extra}")
    if metadata["specification_version"] != "1.0":
        raise ContractError("specification_version must be '1.0'")
    for field in ("dataset_id", "description"):
        if not isinstance(metadata[field], str) or not metadata[field]:
            raise ContractError(f"{field} must be a non-empty string")
    row_count = _non_negative_integer(metadata["row_count"], "row_count")
    label_counts = metadata["label_counts"]
    if not isinstance(label_counts, dict):
        raise ContractError("label_counts must be an object")
    if set(label_counts) != {"positive", "negative"}:
        raise ContractError(
            "label_counts must contain exactly 'positive' and 'negative'"
        )
    positive = _non_negative_integer(label_counts["positive"], "label_counts.positive")
    negative = _non_negative_integer(label_counts["negative"], "label_counts.negative")
    if positive + negative != row_count:
        raise ContractError("positive and negative label counts must sum to row_count")
    for field in (
        "is_held_out_test",
        "is_post_hoc_diagnostic",
        "is_unbiased_external_benchmark",
    ):
        if field in metadata and type(metadata[field]) is not bool:
            raise ContractError(f"{field} must be a boolean")
    if "selection_scope" in metadata and (
        not isinstance(metadata["selection_scope"], str)
        or not metadata["selection_scope"]
    ):
        raise ContractError("selection_scope must be a non-empty string")
    if "target_count" in metadata:
        _non_negative_integer(metadata["target_count"], "target_count")

    frozen = FROZEN_DATASETS.get(metadata["dataset_id"])
    if frozen is not None:
        observed = {
            "row_count": row_count,
            "positive": positive,
            "negative": negative,
        }
        expected = {key: frozen[key] for key in observed}
        if observed != expected:
            raise ContractError(
                f"frozen counts for {metadata['dataset_id']} must be {expected}"
            )
        if "target_count" in frozen and metadata.get("target_count") != frozen["target_count"]:
            raise ContractError(
                f"{metadata['dataset_id']} target_count must be {frozen['target_count']}"
            )
    if metadata["dataset_id"] == "fixed_selected50":
        if metadata.get("is_post_hoc_diagnostic") is not True:
            raise ContractError(
                "fixed_selected50 must declare is_post_hoc_diagnostic=true"
            )
        if metadata.get("is_unbiased_external_benchmark") is not False:
            raise ContractError(
                "fixed_selected50 must declare is_unbiased_external_benchmark=false"
            )


def validate_release(root: Path) -> dict[str, Any]:
    metadata_path = root / "dataset_metadata.json"
    rows_path = root / "rows.jsonl"
    if not metadata_path.is_file() or not rows_path.is_file():
        raise FileNotFoundError("release requires dataset_metadata.json and rows.jsonl")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_dataset_metadata(metadata)
    rows = load_and_validate_rows(rows_path)
    declared = metadata.get("row_count")
    if declared != len(rows):
        raise ValueError(f"row_count mismatch: declared {declared}, observed {len(rows)}")
    counts = {"positive": 0, "negative": 0}
    for row in rows:
        counts["positive" if row["activity_label"] == 1 else "negative"] += 1
    if metadata.get("label_counts") != counts:
        raise ValueError(f"label_counts mismatch: declared {metadata.get('label_counts')}, observed {counts}")
    row_dataset_ids = {row["dataset_id"] for row in rows}
    if row_dataset_ids - {metadata["dataset_id"]}:
        raise ContractError(
            f"row dataset_id values {sorted(row_dataset_ids)} disagree with metadata"
        )
    return {"rows": len(rows), **counts, "valid": True}
