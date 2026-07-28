"""Frozen public score-lineage rules."""

from __future__ import annotations

from typing import Any, Mapping

from .contracts import ContractError, SCORE_KINDS, SCORE_STATUSES
from .paths import normalize_release_path

FROZEN_RESULTS = {
    ("active_only_epoch7_deep", 7): (
        "verified_release_score", 0.642432271756, 0.122907484775
    ),
    ("active_inactive_epoch5_small", 5): (
        "verified_release_score", 0.657286973286, 0.143765336516
    ),
    ("active_inactive_epoch2_valbest_small", 2): (
        "sensitivity_only", 0.634548674183, 0.131236801702
    ),
    ("old_epoch17_small", 17): (
        "historical_only", 0.7711, 0.3798
    ),
}
MODEL_CARD_REQUIRED_FIELDS = frozenset(
    {"model_id", "model_variant", "epoch", "checkpoint_available", "score_status"}
)
MODEL_CARD_OPTIONAL_FIELDS = frozenset(
    {"selection_dataset", "selection_metric", "checkpoint_path"}
)
MODEL_CARD_FIELDS = MODEL_CARD_REQUIRED_FIELDS | MODEL_CARD_OPTIONAL_FIELDS


def validate_model_card(record: Mapping[str, Any]) -> None:
    missing = sorted(MODEL_CARD_REQUIRED_FIELDS - set(record))
    if missing:
        raise ContractError(f"model card is missing required fields: {missing}")
    extra = sorted(set(record) - MODEL_CARD_FIELDS)
    if extra:
        raise ContractError(f"model card contains undeclared fields: {extra}")
    model_id = record["model_id"]
    if (
        not isinstance(model_id, str)
        or len(model_id) != 70
        or not model_id.startswith("model_")
        or any(character not in "0123456789abcdef" for character in model_id[6:])
    ):
        raise ContractError("model_id must be 'model_' followed by 64 lowercase hex digits")
    if not isinstance(record["model_variant"], str):
        raise ContractError("model_variant must be a string")
    if type(record["epoch"]) is not int or record["epoch"] < 0:
        raise ContractError("epoch must be a non-negative integer")
    if type(record["checkpoint_available"]) is not bool:
        raise ContractError("checkpoint_available must be a boolean")
    if record["score_status"] not in SCORE_STATUSES:
        raise ContractError(f"unknown score status: {record['score_status']!r}")
    for field in ("selection_dataset", "selection_metric"):
        if field in record and not isinstance(record[field], str):
            raise ContractError(f"{field} must be a string")
    if "checkpoint_path" in record:
        normalize_release_path(record["checkpoint_path"])
    if (
        record["score_status"] == "verified_release_score"
        and record["checkpoint_available"] is not True
    ):
        raise ContractError(
            "verified_release_score requires checkpoint_available=true"
        )


def validate_score_record(record: Mapping[str, Any]) -> None:
    status = record.get("score_status")
    if status not in SCORE_STATUSES:
        raise ContractError(f"unknown score status: {status!r}")
    if record.get("score_kind") not in SCORE_KINDS:
        raise ContractError("score_kind must identify a computational output")
    if record.get("interpretation") == "measured_affinity":
        raise ContractError("computational scores cannot be described as measured affinity")
    variant = record.get("model_variant")
    epoch = record.get("epoch")
    if status == "verified_release_score":
        if record.get("score_field") == "pred_prob" and record.get("source_dataset") == "fixed_selected50":
            raise ContractError("selected50 manifest pred_prob is not a verified release score")
        if float(record.get("mean_auc")) == 0.490:
            raise ContractError("the historical active-only 0.490 AUC is rejected")
    expected = FROZEN_RESULTS.get((variant, epoch))
    if expected is None:
        if status == "verified_release_score":
            raise ContractError(f"no frozen verified result exists for {(variant, epoch)!r}")
        return
    expected_status, expected_auc, expected_adjusted = expected
    if status != expected_status:
        raise ContractError(
            f"{variant} epoch {epoch} must have score_status={expected_status!r}"
        )
    observed = (float(record.get("mean_auc")), float(record.get("mean_adjusted_logauc")))
    if observed != (expected_auc, expected_adjusted):
        raise ContractError(f"metrics do not match frozen lineage for {(variant, epoch)!r}")
