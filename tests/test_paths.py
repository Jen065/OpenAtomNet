from __future__ import annotations

import pytest

from atomnet_release.paths import normalize_release_path


def test_normalized_relative_posix_path() -> None:
    assert normalize_release_path("targets/GP/pose.pdbqt") == "targets/GP/pose.pdbqt"


@pytest.mark.parametrize(
    "value",
    ["/private/pose.pdbqt", "C:/private/pose.pdbqt", r"targets\GP\pose.pdbqt", "../pose", "./pose", "a//b"],
)
def test_reject_non_public_paths(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_release_path(value)
