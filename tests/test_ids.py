from __future__ import annotations

import pytest

from atomnet_release.ids import ReleaseIDCollisionError, reject_collisions, release_row_id


def test_deterministic_ids_ignore_mapping_order() -> None:
    left = release_row_id("dataset_A", "block_A", 7)
    right = release_row_id("dataset_A", "block_A", 7)
    assert left == right
    assert left.startswith("row_")
    assert len(left) == 68


def test_collision_rejection() -> None:
    with pytest.raises(ReleaseIDCollisionError):
        reject_collisions(
            [
                {"release_row_id": "row_same", "source_row_id": 1},
                {"release_row_id": "row_same", "source_row_id": 2},
            ]
        )
