#!/usr/bin/env python3
"""Deterministic, exhaustive blockwise Morgan--Tanimoto nearest neighbours."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

EXPECTED_GP_SHA256 = "3f13845352bd343cd051009af6331ac9b7bce227dc1b481261247f5d8cc64b34"
QUERY_COLUMNS = (
    "stable_query_id", "gp", "canonical_smiles", "chemistry_status",
    "original_denominator", "eligible_denominator",
)
REFERENCE_COLUMNS = ("stable_reference_id", "canonical_smiles", "source_pool")
RESULT_COLUMNS = (
    "stable_query_id", "gp", "canonical_smiles", "chemistry_status",
    "original_denominator", "eligible_denominator",
    "raw_nn_status", "raw_nn_failure_reason",
    "raw_nn_tanimoto", "raw_nn_reference_id", "raw_nn_canonical_smiles",
    "nonidentical_nn_status", "nonidentical_nn_failure_reason",
    "nonidentical_nn_tanimoto", "nonidentical_nn_reference_id",
    "nonidentical_nn_canonical_smiles",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def hash_ids(ids: Iterable[str]) -> str:
    return sha256_bytes(("\n".join(ids) + "\n").encode("utf-8"))


def morgan_policy(rdkit_version: str) -> dict[str, Any]:
    return {
        "algorithm": "Morgan",
        "radius": 2,
        "fpSize": 2048,
        "fingerprint_type": "ExplicitBitVect",
        "countSimulation": False,
        "includeChirality": True,
        "atom_invariants": "standard_morgan_connectivity",
        "feature_invariants": False,
        "useBondTypes": True,
        "rdkit_version": rdkit_version,
    }


def make_morgan_generator() -> tuple[Any, dict[str, Any]]:
    """Construct the single allowed fingerprint generator."""
    from rdkit import rdBase
    from rdkit.Chem import rdFingerprintGenerator

    policy = morgan_policy(rdBase.rdkitVersion)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=policy["radius"],
        countSimulation=policy["countSimulation"],
        includeChirality=policy["includeChirality"],
        useBondTypes=policy["useBondTypes"],
        fpSize=policy["fpSize"],
    )
    return generator, policy


def load_frozen_gps(path: Path) -> list[str]:
    observed = sha256_file(path)
    if observed != EXPECTED_GP_SHA256:
        raise ValueError(
            f"frozen GP hash mismatch: expected {EXPECTED_GP_SHA256}, observed {observed}"
        )
    gps = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if not gps or any(not gp for gp in gps) or len(gps) != len(set(gps)):
        raise ValueError("frozen GP list is empty or contains blank/duplicate values")
    return gps


def _clean_required(frame: pd.DataFrame, columns: Sequence[str], name: str) -> pd.DataFrame:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    out = frame.loc[:, columns].copy()
    for column in columns:
        out[column] = out[column].astype("string").str.strip()
        if out[column].isna().any() or out[column].eq("").any():
            raise ValueError(f"{name}.{column} contains missing values")
    return out


def validate_query_table(frame: pd.DataFrame, frozen_gps: Sequence[str]) -> pd.DataFrame:
    out = _clean_required(frame, QUERY_COLUMNS, "query table")
    if out.empty:
        raise ValueError("query table is empty")
    if out["stable_query_id"].duplicated().any():
        raise ValueError("query table contains duplicate stable_query_id")
    unexpected = sorted(set(out["gp"]) - set(frozen_gps))
    if unexpected:
        raise ValueError(f"query table contains unexpected GP values: {unexpected[:10]}")
    for column in ("original_denominator", "eligible_denominator"):
        values = pd.to_numeric(out[column], errors="coerce")
        if values.isna().any() or (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f"query table.{column} must contain nonnegative integers")
        out[column] = values.astype("int64")
    return out.sort_values("stable_query_id", kind="mergesort").reset_index(drop=True)


def validate_reference_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = _clean_required(frame, REFERENCE_COLUMNS, "reference table")
    if out["stable_reference_id"].duplicated().any():
        raise ValueError("reference table contains duplicate stable_reference_id")
    return out.sort_values("stable_reference_id", kind="mergesort").reset_index(drop=True)


def fingerprint_smiles(smiles: Sequence[str], generator: Any) -> list[Any]:
    from rdkit import Chem

    result = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"RDKit failed to parse canonical SMILES: {value!r}")
        result.append(generator.GetFingerprint(molecule))
    return result


@dataclass(frozen=True)
class _Best:
    similarity: float
    reference_id: str
    canonical_smiles: str


def _choose(current: _Best | None, similarity: float, ref_id: str, smiles: str) -> _Best:
    candidate = _Best(float(similarity), ref_id, smiles)
    if current is None:
        return candidate
    if candidate.similarity > current.similarity:
        return candidate
    if candidate.similarity == current.similarity and candidate.reference_id < current.reference_id:
        return candidate
    return current


def exact_blockwise_search(
    queries: pd.DataFrame,
    references: pd.DataFrame,
    query_fps: Sequence[Any],
    reference_fps: Sequence[Any],
    reference_block_size: int,
) -> pd.DataFrame:
    """Search every reference once per query without a query/reference matrix."""
    from rdkit import DataStructs

    if reference_block_size <= 0:
        raise ValueError("reference_block_size must be positive")
    if len(queries) != len(query_fps) or len(references) != len(reference_fps):
        raise ValueError("fingerprint/table length mismatch")
    rows: list[dict[str, Any]] = []
    for query, query_fp in zip(queries.to_dict("records"), query_fps):
        raw: _Best | None = None
        novel: _Best | None = None
        query_smiles = str(query["canonical_smiles"])
        for start in range(0, len(references), reference_block_size):
            stop = min(start + reference_block_size, len(references))
            similarities = DataStructs.BulkTanimotoSimilarity(
                query_fp, list(reference_fps[start:stop])
            )
            block = references.iloc[start:stop]
            for reference, similarity in zip(block.to_dict("records"), similarities):
                ref_id = str(reference["stable_reference_id"])
                ref_smiles = str(reference["canonical_smiles"])
                raw = _choose(raw, similarity, ref_id, ref_smiles)
                if ref_smiles != query_smiles:
                    novel = _choose(novel, similarity, ref_id, ref_smiles)
        row = {column: query[column] for column in QUERY_COLUMNS}
        for prefix, best in (("raw_nn", raw), ("nonidentical_nn", novel)):
            row[f"{prefix}_status"] = "OK" if best is not None else "NOT_ESTIMABLE"
            row[f"{prefix}_failure_reason"] = (
                pd.NA if best is not None else
                ("NO_REFERENCES" if prefix == "raw_nn" else "NO_NONIDENTICAL_REFERENCE")
            )
            row[f"{prefix}_tanimoto"] = math.nan if best is None else best.similarity
            row[f"{prefix}_reference_id"] = pd.NA if best is None else best.reference_id
            row[f"{prefix}_canonical_smiles"] = (
                pd.NA if best is None else best.canonical_smiles
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def implementation_hash(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
