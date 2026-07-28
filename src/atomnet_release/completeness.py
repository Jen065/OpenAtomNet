"""Artifact completeness auditing without implicit exclusions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import ContractError
from .manifests import PATH_FIELDS, load_and_validate_rows

REPORT_FIELDS = frozenset(
    {"rows_examined", "rows_dropped", "missing_count", "missing", "complete"}
)
MISSING_FIELDS = frozenset({"release_row_id", "field", "path"})


def validate_completeness_report(report: Any) -> None:
    if not isinstance(report, dict) or set(report) != REPORT_FIELDS:
        raise ContractError(
            "completeness report must contain exactly the declared report fields"
        )
    for field in ("rows_examined", "missing_count"):
        if type(report[field]) is not int or report[field] < 0:
            raise ContractError(f"{field} must be a non-negative integer")
    if report["rows_dropped"] != 0 or type(report["rows_dropped"]) is not int:
        raise ContractError("rows_dropped must be integer zero")
    if type(report["complete"]) is not bool:
        raise ContractError("complete must be a boolean")
    if not isinstance(report["missing"], list):
        raise ContractError("missing must be an array")
    for item in report["missing"]:
        if not isinstance(item, dict) or set(item) != MISSING_FIELDS:
            raise ContractError(
                "each missing item must contain exactly release_row_id, field, and path"
            )
        for field in MISSING_FIELDS:
            if not isinstance(item[field], str):
                raise ContractError(f"missing item {field} must be a string")


def audit_completeness(root: Path) -> dict[str, Any]:
    rows = load_and_validate_rows(root / "rows.jsonl")
    missing: list[dict[str, Any]] = []
    for row in rows:
        for field in PATH_FIELDS:
            relative = row.get(field)
            if relative is not None and not (root / relative).is_file():
                missing.append(
                    {"release_row_id": row["release_row_id"], "field": field, "path": relative}
                )
    report = {
        "rows_examined": len(rows),
        "rows_dropped": 0,
        "missing_count": len(missing),
        "missing": missing,
        "complete": not missing,
    }
    validate_completeness_report(report)
    return report
