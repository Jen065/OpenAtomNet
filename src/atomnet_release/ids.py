"""Deterministic release identifiers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any


class ReleaseIDCollisionError(ValueError):
    """Raised when one release ID maps to distinct canonical records."""


def canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def release_id(namespace: str, identity: Mapping[str, Any]) -> str:
    if not namespace or not namespace.isascii():
        raise ValueError("namespace must be non-empty ASCII")
    digest = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()
    return f"{namespace}_{digest}"


def release_row_id(dataset_id: str, source_block: str, source_row_id: Any) -> str:
    """Return the frozen row ID derived from source identity, not row content."""
    return release_id(
        "row",
        {
            "dataset_id": dataset_id,
            "source_block": source_block,
            "source_row_id": source_row_id,
        },
    )


def reject_collisions(
    records: Iterable[Mapping[str, Any]], *, id_key: str = "release_row_id"
) -> None:
    seen: dict[str, str] = {}
    for record in records:
        identifier = record.get(id_key)
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"record has no non-empty {id_key!r}")
        payload = canonical_json({key: value for key, value in record.items() if key != id_key})
        previous = seen.setdefault(identifier, payload)
        if previous != payload:
            raise ReleaseIDCollisionError(f"release ID collision: {identifier}")
