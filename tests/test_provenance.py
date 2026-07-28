from __future__ import annotations

import pytest

from atomnet_release.contracts import ContractError
from atomnet_release.provenance import validate_score_record


def score(**overrides):
    record = {
        "score_kind": "openatomnet",
        "score_status": "unavailable",
        "model_variant": "unreleased",
        "epoch": 0,
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    "status",
    [
        "verified_release_score",
        "sensitivity_only",
        "historical_only",
        "unavailable",
        "rejected_legacy_score",
    ],
)
def test_frozen_score_status_vocabulary(status: str) -> None:
    record = score(score_status=status)
    if status == "verified_release_score":
        record.update(
            model_variant="active_only_epoch7_deep",
            epoch=7,
            mean_auc=0.642432271756,
            mean_adjusted_logauc=0.122907484775,
        )
    validate_score_record(record)


@pytest.mark.parametrize("status", ["verified", "obsolete_rejected"])
def test_old_score_status_vocabulary_is_rejected(status: str) -> None:
    with pytest.raises(ContractError):
        validate_score_record(score(score_status=status))


def test_old_metrics_are_retained_as_historical_only() -> None:
    validate_score_record(
        score(
            score_status="historical_only",
            model_variant="old_epoch17_small",
            epoch=17,
            mean_auc=0.7711,
            mean_adjusted_logauc=0.3798,
        )
    )
    with pytest.raises(ContractError, match="historical_only"):
        validate_score_record(
            score(
                score_status="verified_release_score",
                model_variant="old_epoch17_small",
                epoch=17,
                mean_auc=0.7711,
                mean_adjusted_logauc=0.3798,
            )
        )


def test_epoch2_metrics_are_retained_as_sensitivity_only() -> None:
    record = score(
        score_status="sensitivity_only",
        model_variant="active_inactive_epoch2_valbest_small",
        epoch=2,
        mean_auc=0.634548674183,
        mean_adjusted_logauc=0.131236801702,
    )
    validate_score_record(record)
    with pytest.raises(ContractError, match="sensitivity_only"):
        validate_score_record({**record, "score_status": "verified_release_score"})


def test_historical_0490_cannot_be_verified() -> None:
    with pytest.raises(ContractError, match="0.490"):
        validate_score_record(
            score(
                score_status="verified_release_score",
                model_variant="active_only_epoch7_deep",
                epoch=7,
                mean_auc=0.490,
                mean_adjusted_logauc=0.122907484775,
            )
        )


def test_selected50_pred_prob_cannot_be_verified() -> None:
    with pytest.raises(ContractError, match="pred_prob"):
        validate_score_record(
            score(
                score_status="verified_release_score",
                model_variant="active_only_epoch7_deep",
                epoch=7,
                mean_auc=0.642432271756,
                mean_adjusted_logauc=0.122907484775,
                source_dataset="fixed_selected50",
                score_field="pred_prob",
            )
        )


def test_frozen_epoch5_verified_result() -> None:
    validate_score_record(
        score(
            score_status="verified_release_score",
            model_variant="active_inactive_epoch5_small",
            epoch=5,
            mean_auc=0.657286973286,
            mean_adjusted_logauc=0.143765336516,
        )
    )
