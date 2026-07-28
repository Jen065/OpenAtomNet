"""Public path normalization."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


def normalize_release_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("release path must be a non-empty string")
    if "\\" in value or _WINDOWS_DRIVE.match(value):
        raise ValueError(f"Windows paths are forbidden in public manifests: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise ValueError(f"absolute paths are forbidden in public manifests: {value!r}")
    if any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"path must be normalized and release-relative: {value!r}")
    normalized = path.as_posix()
    if normalized != value:
        raise ValueError(f"path must already be normalized: {value!r}; expected {normalized!r}")
    return normalized
