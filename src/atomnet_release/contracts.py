"""Controlled vocabularies and scientific release invariants."""

from __future__ import annotations

NEGATIVE_SOURCES = frozenset(
    {"not_applicable_active", "pmd", "measured_inactive", "unknown_negative_source"}
)
POSE_POLICIES = frozenset(
    {"all_models_occupancy_union", "top1_only", "single_effective_model", "unknown"}
)
SCORE_STATUSES = frozenset(
    {
        "verified_release_score",
        "sensitivity_only",
        "historical_only",
        "unavailable",
        "rejected_legacy_score",
    }
)
SCORE_KINDS = frozenset({"smina", "openatomnet"})
QC_STATUSES = frozenset({"pass", "fail", "unresolved", "not_applicable"})


class ContractError(ValueError):
    """Raised when public release data violates a scientific contract."""


def validate_negative_source(value: str | None, activity_label: int) -> None:
    if type(activity_label) is not int or activity_label not in (0, 1):
        raise ContractError(f"activity_label must be 0 or 1, got {activity_label!r}")
    if value not in NEGATIVE_SOURCES:
        raise ContractError(f"negative_source must be one of {sorted(NEGATIVE_SOURCES)}, got {value!r}")
    if activity_label == 0 and value == "not_applicable_active":
        raise ContractError(
            "negative rows cannot use negative_source='not_applicable_active'"
        )
    if activity_label == 1 and value != "not_applicable_active":
        raise ContractError(
            "positive rows must use negative_source='not_applicable_active'"
        )


def validate_pose_policy(value: str) -> None:
    if value not in POSE_POLICIES:
        raise ContractError(f"pose_policy must be one of {sorted(POSE_POLICIES)}, got {value!r}")


def validate_qc_status(value: str, field: str) -> None:
    if value not in QC_STATUSES:
        raise ContractError(
            f"{field} must be one of {sorted(QC_STATUSES)}, got {value!r}"
        )
