from __future__ import annotations

from pathlib import Path

import pytest

from atomnet_release.contracts import ContractError
from atomnet_release.ids import release_row_id
from atomnet_release.manifests import adapt_source_row, load_and_validate_rows


def test_malformed_row_is_not_silently_dropped(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    first_id = release_row_id("dataset_test", "block", 0)
    second_id = release_row_id("dataset_test", "block", 1)
    path.write_text(
        f'{{"release_row_id":"{first_id}","dataset_id":"dataset_test","source_block":"block",'
        '"source_row_id":0,"pair_id":"p0","compound_id":"c0","target_id":"t","gp":"GP",'
        '"activity_label":1,"negative_source":"not_applicable_active","pose_policy":"top1_only"}\n'
        f'{{"release_row_id":"{second_id}","dataset_id":"dataset_test","source_block":"block",'
        '"source_row_id":1,"pair_id":"p1","compound_id":"c1","target_id":"t","gp":"GP",'
        '"activity_label":0,"negative_source":"inactive","pose_policy":"top1_only"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_and_validate_rows(path)


def test_blank_line_is_not_silently_dropped(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ContractError):
        load_and_validate_rows(path)


def test_source_aliases_map_to_public_fields() -> None:
    adapted = adapt_source_row({"row_i": 4, "label": 1})
    assert adapted == {"source_row_id": 4, "activity_label": 1}
    assert "row_i" not in adapted and "label" not in adapted
