from __future__ import annotations

import json
from pathlib import Path

import pytest

from atomnet_release.completeness import validate_completeness_report
from atomnet_release.contracts import ContractError
from atomnet_release.ids import release_row_id
from atomnet_release.manifests import validate_row
from atomnet_release.provenance import validate_model_card
from atomnet_release.validation import validate_dataset_metadata, validate_release


def valid_row(**changes):
    row = {
        "dataset_id": "dataset_test",
        "source_block": "block",
        "source_row_id": 1,
        "pair_id": "pair-1",
        "compound_id": "compound-1",
        "target_id": "TARGET",
        "gp": "TARGET",
        "activity_label": 1,
        "negative_source": "not_applicable_active",
        "pose_policy": "single_effective_model",
        "pose_qc_status": "pass",
        "voxelisation_qc_status": "not_applicable",
        "receptor_path": "receptors/receptor.pdbqt",
        "ligand_path": None,
        "docked_pose_path": "docked/pose.pdbqt",
        "voxel_path": None,
    }
    row["release_row_id"] = release_row_id(
        row["dataset_id"], row["source_block"], row["source_row_id"]
    )
    row.update(changes)
    return row


def valid_metadata(**changes):
    metadata = {
        "specification_version": "1.0",
        "dataset_id": "dataset_test",
        "description": "Synthetic metadata",
        "row_count": 2,
        "label_counts": {"positive": 1, "negative": 1},
    }
    metadata.update(changes)
    return metadata


def test_row_rejects_extra_and_missing_fields() -> None:
    with pytest.raises(ContractError, match="undeclared"):
        validate_row(valid_row(extra_field="forbidden"))
    row = valid_row()
    del row["pair_id"]
    with pytest.raises(ContractError, match="missing required"):
        validate_row(row)


def test_row_rejects_bool_label_and_wrong_scalar_type() -> None:
    with pytest.raises(ContractError, match="activity_label"):
        validate_row(valid_row(activity_label=True))
    with pytest.raises(ContractError, match="compound_id"):
        validate_row(valid_row(compound_id=7))


@pytest.mark.parametrize("field", ["pose_qc_status", "voxelisation_qc_status"])
@pytest.mark.parametrize("status", [None, "", "passed", "unknown"])
def test_row_qc_fields_are_independently_validated(field: str, status: object) -> None:
    with pytest.raises(ContractError, match=field):
        validate_row(valid_row(**{field: status}))


@pytest.mark.parametrize("field", ["pose_qc_status", "voxelisation_qc_status"])
@pytest.mark.parametrize("status", ["pass", "fail", "unresolved", "not_applicable"])
def test_row_qc_fields_independently_accept_vocabulary(
    field: str, status: str
) -> None:
    validate_row(valid_row(**{field: status}))


def test_metadata_missing_field_and_count_consistency() -> None:
    metadata = valid_metadata()
    del metadata["description"]
    with pytest.raises(ContractError, match="missing required"):
        validate_dataset_metadata(metadata)
    with pytest.raises(ContractError, match="sum to row_count"):
        validate_dataset_metadata(
            valid_metadata(label_counts={"positive": 1, "negative": 0})
        )
    with pytest.raises(ContractError, match="non-negative integer"):
        validate_dataset_metadata(valid_metadata(row_count=True))


def test_metadata_rejects_incorrect_frozen_counts() -> None:
    with pytest.raises(ContractError, match="frozen counts"):
        validate_dataset_metadata(
            valid_metadata(
                dataset_id="old_training",
                row_count=1,
                label_counts={"positive": 1, "negative": 0},
            )
        )


def test_selected50_requires_claim_boundary() -> None:
    selected50 = valid_metadata(
        dataset_id="fixed_selected50",
        row_count=90968,
        label_counts={"positive": 2700, "negative": 88268},
        target_count=50,
    )
    with pytest.raises(ContractError, match="post_hoc"):
        validate_dataset_metadata(selected50)
    selected50["is_post_hoc_diagnostic"] = True
    with pytest.raises(ContractError, match="unbiased_external"):
        validate_dataset_metadata(selected50)
    selected50["is_unbiased_external_benchmark"] = False
    validate_dataset_metadata(selected50)


def test_valid_synthetic_fixture() -> None:
    root = Path(__file__).resolve().parents[1] / "examples" / "synthetic_target"
    assert validate_release(root)["valid"] is True


def test_model_card_and_completeness_report_constraints() -> None:
    validate_model_card(
        {
            "model_id": "model_" + "a" * 64,
            "model_variant": "synthetic",
            "epoch": 0,
            "checkpoint_available": False,
            "score_status": "unavailable",
        }
    )
    with pytest.raises(ContractError, match="undeclared"):
        validate_model_card(
            {
                "model_id": "model_" + "a" * 64,
                "model_variant": "synthetic",
                "epoch": 0,
                "checkpoint_available": False,
                "score_status": "unavailable",
                "extra": True,
            }
        )
    validate_completeness_report(
        {
            "rows_examined": 0,
            "rows_dropped": 0,
            "missing_count": 0,
            "missing": [],
            "complete": True,
        }
    )


def test_schema_files_are_valid_json() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "schemas").glob("*.schema.json")):
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
