from __future__ import annotations

import pytest

from atomnet_release.contracts import (
    ContractError,
    validate_negative_source,
    validate_pose_policy,
    validate_qc_status,
)


@pytest.mark.parametrize("source", ["pmd", "measured_inactive", "unknown_negative_source"])
def test_negative_source_vocabulary(source: str) -> None:
    validate_negative_source(source, 0)

def test_positive_negative_source_vocabulary() -> None:
    validate_negative_source("not_applicable_active", 1)


@pytest.mark.parametrize("source", ["inactive", "decoy", None, "not_applicable_active"])
def test_invalid_negative_source(source: str | None) -> None:
    with pytest.raises(ContractError):
        validate_negative_source(source, 0)


@pytest.mark.parametrize(
    "policy", ["all_models_occupancy_union", "top1_only", "single_effective_model", "unknown"]
)
def test_pose_policy_vocabulary(policy: str) -> None:
    validate_pose_policy(policy)


@pytest.mark.parametrize("policy", ["first_model", "top1", "all_retained_combined"])
def test_invalid_pose_policy(policy: str) -> None:
    with pytest.raises(ContractError):
        validate_pose_policy(policy)


def test_positive_rows_cannot_have_null_negative_source() -> None:
    with pytest.raises(ContractError):
        validate_negative_source(None, 1)


@pytest.mark.parametrize("status", ["pass", "fail", "unresolved", "not_applicable"])
def test_qc_status_vocabulary(status: str) -> None:
    validate_qc_status(status, "pose_qc_status")


@pytest.mark.parametrize("status", [None, "", "passed", "unknown", "not_checked"])
def test_invalid_qc_status(status: str | None) -> None:
    with pytest.raises(ContractError):
        validate_qc_status(status, "pose_qc_status")
