#!/usr/bin/env python3
"""Fail-closed, class-aware chemistry contracts for the old AtomNet training set."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


EXPECTED_SAMPLE_SHA256 = (
    "15af8f5abf223b0e01825c484774c0f6610c2c533378b2a9800f3a877fc40e44"
)
OLD_TRAINING_CONTRACT_ID = "old652364_minus_active49"
EXPECTED_OLD_COUNTS: dict[str, int] = {
    "total_rows": 652_364,
    "positive_rows": 21_044,
    "negative_rows": 631_320,
    "positive_nonmissing_active_ids": 21_044,
    "positive_nonmissing_original_structures": 21_044,
    "positive_nonmissing_modeled_structures": 21_044,
    "positive_unique_compound_ids": 19_417,
    "positive_unique_canonical_structures": 19_415,
    "negative_direct_decoy_smiles": 631_320,
    "negative_missing_structures": 0,
    "negative_parse_failures": 0,
    "negative_conflicting_zinc_ids": 0,
    "negative_unique_zinc_ids": 413_356,
    "negative_unique_raw_decoy_smiles": 413_295,
    "negative_unique_canonical_decoy_structures": 413_295,
    "negative_unique_gp_canonical_decoy_structures": 563_666,
    "negative_gp": 134,
    "negative_unresolved_rows": 0,
}

SOURCE_REQUIRED_COLUMNS = (
    "gp_keyaudit",
    "compound_chembl_id_keyaudit",
    "zinc_id_keyaudit",
    "label_keyaudit",
    "gp",
    "compound_chembl_id",
    "label",
    "smiles",
    "canonical_smiles",
    "zinc_id",
    "decoy_smiles",
    "pair_stem",
    "ligand_clean_path",
    "dock_raw_path",
)
ROW_META_REQUIRED_COLUMNS = SOURCE_REQUIRED_COLUMNS + (
    "_e1_original_row_index",
    "_e1_ligand_path_resolved",
    "_e1_status",
    "_old_rebuild_source_shard",
    "_old_rebuild_row_offset",
)
MISSING_COLUMNS = (
    "old_row_id",
    "gp",
    "label",
    "stable_compound_id",
    "structure_source_field",
    "original_structure",
    "structure_input",
    "failure_reason",
)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_reference_id(namespace: str, canonical_smiles: str) -> str:
    payload = f"{namespace}\0{canonical_smiles}".encode("utf-8")
    return f"{namespace}_{hashlib.sha256(payload).hexdigest()}"


def _clean_string(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    return out.mask(out.eq(""))


def _normalized_key_string(series: pd.Series) -> pd.Series:
    return _clean_string(series).str.replace(r"\.0$", "", regex=True)


def _require_columns(frame: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _normalize_labels(series: pd.Series, name: str) -> pd.Series:
    labels = pd.to_numeric(series, errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"{name} contains missing or non-binary labels")
    return labels.astype("int8")


def _validate_key_audit(frame: pd.DataFrame, name: str) -> None:
    pairs = (
        ("gp_keyaudit", "gp"),
        ("compound_chembl_id_keyaudit", "compound_chembl_id"),
        ("zinc_id_keyaudit", "zinc_id"),
    )
    for audit, ordinary in pairs:
        left = _normalized_key_string(frame[audit]).fillna("<NA>")
        right = _normalized_key_string(frame[ordinary]).fillna("<NA>")
        mismatch = left.ne(right)
        if mismatch.any():
            raise ValueError(
                f"{name} key-audit mismatch for {audit}/{ordinary}: "
                f"{int(mismatch.sum())} rows"
            )
    audit_label = _normalize_labels(frame["label_keyaudit"], f"{name}.label_keyaudit")
    label = _normalize_labels(frame["label"], f"{name}.label")
    if not audit_label.equals(label):
        raise ValueError(f"{name} key-audit mismatch for label_keyaudit/label")


def _semantic_key(frame: pd.DataFrame) -> pd.Series:
    label = _normalize_labels(frame["label"], "semantic key label")
    gp = _normalized_key_string(frame["gp"]).fillna("<NA>")
    parent = _normalized_key_string(frame["compound_chembl_id"]).fillna("<NA>")
    zinc = _normalized_key_string(frame["zinc_id"]).fillna("<ACTIVE>")
    zinc = zinc.where(label.eq(0), "<ACTIVE>")
    return (
        label.astype(str)
        + "\x1f"
        + gp.astype(str)
        + "\x1f"
        + parent.astype(str)
        + "\x1f"
        + zinc.astype(str)
    )


def validate_and_align_rows(
    sample_index: pd.DataFrame, row_meta: pd.DataFrame
) -> pd.DataFrame:
    """Validate both manifests and align source chemistry to persisted row IDs."""
    _require_columns(sample_index, SOURCE_REQUIRED_COLUMNS, "sample_index")
    _require_columns(row_meta, ROW_META_REQUIRED_COLUMNS, "row_meta")
    _validate_key_audit(sample_index, "sample_index")
    _validate_key_audit(row_meta, "row_meta")
    if len(sample_index) != len(row_meta):
        raise ValueError(
            f"sample-index/row-meta row mismatch: {len(sample_index)} != {len(row_meta)}"
        )

    meta = row_meta.copy()
    for column in ("_old_rebuild_row_offset", "_e1_original_row_index"):
        values = pd.to_numeric(meta[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{column} contains null or non-numeric values")
        if values.duplicated().any():
            raise ValueError(f"{column} is not unique")
        meta[column] = values.astype("int64")
    disagree = meta["_old_rebuild_row_offset"].ne(meta["_e1_original_row_index"])
    if disagree.any():
        raise ValueError(
            "persisted row indices disagree: "
            f"{int(disagree.sum())} rows"
        )
    status = _clean_string(meta["_e1_status"])
    if status.isna().any() or not status.eq("OK").all():
        raise ValueError(
            "_e1_status must be OK for every row; "
            f"invalid={int((~status.eq('OK')).sum())}"
        )

    source = sample_index.copy()
    source["_semantic_key"] = _semantic_key(source)
    meta["_semantic_key"] = _semantic_key(meta)
    if source["_semantic_key"].duplicated().any():
        raise ValueError("sample_index has duplicate GP+parent+ZINC assignments")
    if meta["_semantic_key"].duplicated().any():
        raise ValueError("row_meta has duplicate GP+parent+ZINC assignments")

    source_keys = set(source["_semantic_key"])
    meta_keys = set(meta["_semantic_key"])
    if source_keys != meta_keys:
        raise ValueError(
            "sample-index/row-meta semantic key mismatch: "
            f"missing={len(source_keys - meta_keys)}, extra={len(meta_keys - source_keys)}"
        )

    source_chemistry = source[
        [
            "_semantic_key",
            "smiles",
            "canonical_smiles",
            "decoy_smiles",
            "pair_stem",
            "ligand_clean_path",
            "dock_raw_path",
        ]
    ].rename(columns={c: f"{c}_source" for c in (
        "smiles", "canonical_smiles", "decoy_smiles", "pair_stem",
        "ligand_clean_path", "dock_raw_path"
    )})
    aligned = meta.merge(
        source_chemistry, on="_semantic_key", how="left", validate="one_to_one"
    )
    for column in (
        "smiles",
        "canonical_smiles",
        "decoy_smiles",
        "pair_stem",
        "ligand_clean_path",
        "dock_raw_path",
    ):
        left = _clean_string(aligned[column]).fillna("<NA>")
        right = _clean_string(aligned[f"{column}_source"]).fillna("<NA>")
        mismatch = left.ne(right)
        if mismatch.any():
            raise ValueError(
                f"sample-index/row-meta conflict for {column}: "
                f"{int(mismatch.sum())} rows"
            )
        aligned = aligned.drop(columns=f"{column}_source")
    return aligned.drop(columns="_semantic_key").sort_values(
        "_old_rebuild_row_offset", kind="mergesort"
    ).reset_index(drop=True)


def _canonicalize_values(
    values: pd.Series, row_ids: pd.Series, role: str
) -> tuple[pd.Series, int]:
    try:
        from rdkit import Chem
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("RDKit is required") from exc
    cleaned = _clean_string(values)
    missing = cleaned.isna()
    if missing.any():
        ids = row_ids[missing].astype(str).head(10).tolist()
        raise ValueError(f"{role} missing structures at stable row IDs {ids}")
    mapping: dict[str, str] = {}
    failures: list[str] = []
    for raw in sorted(cleaned.astype(str).unique()):
        molecule = Chem.MolFromSmiles(raw)
        if molecule is None:
            failures.append(raw)
        else:
            mapping[raw] = Chem.MolToSmiles(
                molecule, canonical=True, isomericSmiles=True
            )
    if failures:
        failed = cleaned.astype(str).isin(failures)
        ids = row_ids[failed].astype(str).head(10).tolist()
        raise ValueError(
            f"{role} has {len(failures)} invalid unique SMILES at stable row IDs {ids}"
        )
    return cleaned.astype(str).map(mapping).astype("string"), len(failures)


def build_old_training_chemistry(
    sample_index: pd.DataFrame,
    row_meta: pd.DataFrame,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build deterministic row, reference, provenance, and availability tables."""
    aligned = validate_and_align_rows(sample_index, row_meta)
    aligned["label"] = _normalize_labels(aligned["label"], "row_meta.label")
    positive = aligned["label"].eq(1)
    negative = aligned["label"].eq(0)
    old_row_id = aligned["_old_rebuild_row_offset"].astype("int64")

    active_id = _clean_string(aligned["compound_chembl_id"])
    active_original = _clean_string(aligned["smiles"])
    parent_canonical = _clean_string(aligned["canonical_smiles"])
    zinc = _clean_string(aligned["zinc_id"])
    decoy_original = _clean_string(aligned["decoy_smiles"])

    if active_id[positive].isna().any():
        raise ValueError("positive rows contain missing compound_chembl_id")
    if active_original[positive].isna().any():
        raise ValueError("positive rows contain missing original active SMILES")
    if zinc[positive].notna().any() or decoy_original[positive].notna().any():
        raise ValueError("positive rows must not contain zinc_id or decoy_smiles")
    if zinc[negative].isna().any():
        ids = old_row_id[negative & zinc.isna()].head(10).tolist()
        raise ValueError(f"negative rows contain missing zinc_id at stable row IDs {ids}")

    modeled = pd.Series(pd.NA, index=aligned.index, dtype="string")
    modeled.loc[positive], _ = _canonicalize_values(
        parent_canonical[positive], old_row_id[positive], "positive canonical_smiles"
    )
    modeled.loc[negative], negative_parse_failures = _canonicalize_values(
        decoy_original[negative], old_row_id[negative], "negative decoy_smiles"
    )

    # A stable ZINC identity may not map to conflicting canonical chemistry.
    zinc_map = pd.DataFrame(
        {"zinc_id": zinc[negative], "canonical": modeled[negative]}
    ).groupby("zinc_id", dropna=False)["canonical"].nunique(dropna=False)
    conflicts = zinc_map[zinc_map.ne(1)]
    if len(conflicts):
        raise ValueError(
            "conflicting canonical chemistry for zinc_id: "
            + ",".join(map(str, conflicts.index[:10]))
        )

    audit = pd.DataFrame(
        {
            "old_row_id": old_row_id,
            "e1_original_row_index": aligned["_e1_original_row_index"].astype("int64"),
            "source_shard": _clean_string(aligned["_old_rebuild_source_shard"]),
            "gp": _clean_string(aligned["gp"]),
            "label": aligned["label"],
            "chemistry_class": positive.map({True: "active", False: "pmd_decoy"}),
            "stable_compound_id": active_id.where(positive, zinc),
            "stable_active_id": active_id.where(positive),
            "stable_decoy_id": zinc.where(negative),
            "original_active_smiles": active_original.where(positive),
            "declared_active_canonical_smiles": parent_canonical.where(positive),
            "original_decoy_smiles": decoy_original.where(negative),
            "canonical_modeled_smiles": modeled,
            "parent_active_id": active_id.where(negative),
            "parent_active_canonical_smiles": parent_canonical.where(negative),
            "structure_source_field": positive.map(
                {True: "canonical_smiles", False: "decoy_smiles"}
            ),
            "resolution_method": positive.map(
                {
                    True: "direct_active_canonical_rdkit_canonicalized",
                    False: "direct_decoy_smiles_rdkit_canonicalized",
                }
            ),
            "pair_stem": _clean_string(aligned["pair_stem"]),
            "ligand_clean_path": _clean_string(aligned["ligand_clean_path"]),
            "dock_raw_path": _clean_string(aligned["dock_raw_path"]),
            "e1_ligand_path_resolved": _clean_string(
                aligned["_e1_ligand_path_resolved"]
            ),
            "structure_status": "PASS",
            "failure_reason": "",
        }
    ).sort_values("old_row_id", kind="mergesort").reset_index(drop=True)

    active = audit[audit["label"].eq(1)].copy()
    active_reference = (
        active.groupby("canonical_modeled_smiles", sort=True, dropna=False)
        .agg(
            assignment_row_count=("old_row_id", "size"),
            distinct_active_id_count=("stable_active_id", "nunique"),
            distinct_gp_count=("gp", "nunique"),
        )
        .reset_index()
    )
    active_reference.insert(
        0,
        "reference_id",
        active_reference["canonical_modeled_smiles"].map(
            lambda value: stable_reference_id(
                f"{OLD_TRAINING_CONTRACT_ID}_active", str(value)
            )
        ),
    )
    if active_reference["reference_id"].duplicated().any():
        raise ValueError("duplicate old-active reference IDs")

    provenance = audit[audit["label"].eq(0)][
        [
            "old_row_id",
            "gp",
            "parent_active_id",
            "parent_active_canonical_smiles",
            "stable_decoy_id",
            "original_decoy_smiles",
            "canonical_modeled_smiles",
            "pair_stem",
            "ligand_clean_path",
            "dock_raw_path",
            "e1_ligand_path_resolved",
            "source_shard",
            "resolution_method",
        ]
    ].sort_values("old_row_id", kind="mergesort").reset_index(drop=True)
    assignment_key = ["gp", "parent_active_id", "stable_decoy_id"]
    if provenance.duplicated(assignment_key).any():
        raise ValueError("duplicate GP+parent+ZINC assignments")

    pmd_reference = (
        provenance.groupby("canonical_modeled_smiles", sort=True, dropna=False)
        .agg(
            assignment_row_count=("old_row_id", "size"),
            distinct_zinc_id_count=("stable_decoy_id", "nunique"),
            distinct_parent_count=("parent_active_id", "nunique"),
            distinct_gp_count=("gp", "nunique"),
            distinct_pair_count=("pair_stem", "nunique"),
            distinct_ligand_path_count=("ligand_clean_path", "nunique"),
            distinct_docking_path_count=("dock_raw_path", "nunique"),
        )
        .reset_index()
    )
    pmd_reference["cross_target_reuse_count"] = (
        pmd_reference["distinct_gp_count"] - 1
    ).clip(lower=0)
    pmd_reference.insert(
        0,
        "reference_id",
        pmd_reference["canonical_modeled_smiles"].map(
            lambda value: stable_reference_id(
                f"{OLD_TRAINING_CONTRACT_ID}_pmd", str(value)
            )
        ),
    )
    if pmd_reference["reference_id"].duplicated().any():
        raise ValueError("duplicate old-PMD reference IDs")

    availability_rows: list[dict[str, Any]] = []
    for gp in sorted(audit["gp"].dropna().astype(str).unique()):
        group = audit[audit["gp"].eq(gp)]
        pos = group[group["label"].eq(1)]
        neg = group[group["label"].eq(0)]
        availability_rows.append(
            {
                "gp": gp,
                "positive_rows": len(pos),
                "positive_valid_structures": int(pos["structure_status"].eq("PASS").sum()),
                "positive_unique_canonical_structures": pos[
                    "canonical_modeled_smiles"
                ].nunique(),
                "negative_rows": len(neg),
                "negative_valid_structures": int(neg["structure_status"].eq("PASS").sum()),
                "negative_unique_canonical_structures": neg[
                    "canonical_modeled_smiles"
                ].nunique(),
                "positive_status": "PASS" if len(pos) else "NOT_ESTIMABLE",
                "negative_status": "PASS" if len(neg) else "NOT_ESTIMABLE",
                "missing_reason": "",
            }
        )
    availability = pd.DataFrame(availability_rows)
    missing = pd.DataFrame(columns=MISSING_COLUMNS)

    counts = {
        "total_rows": len(audit),
        "positive_rows": len(active),
        "negative_rows": len(provenance),
        "positive_nonmissing_active_ids": int(active["stable_active_id"].notna().sum()),
        "positive_nonmissing_original_structures": int(
            active["original_active_smiles"].notna().sum()
        ),
        "positive_nonmissing_modeled_structures": int(
            active["canonical_modeled_smiles"].notna().sum()
        ),
        "positive_unique_compound_ids": int(active["stable_active_id"].nunique()),
        "positive_unique_canonical_structures": int(
            active["canonical_modeled_smiles"].nunique()
        ),
        "negative_direct_decoy_smiles": int(
            provenance["original_decoy_smiles"].notna().sum()
        ),
        "negative_missing_structures": 0,
        "negative_parse_failures": int(negative_parse_failures),
        "negative_conflicting_zinc_ids": int(len(conflicts)),
        "negative_unique_zinc_ids": int(provenance["stable_decoy_id"].nunique()),
        "negative_unique_raw_decoy_smiles": int(
            provenance["original_decoy_smiles"].nunique()
        ),
        "negative_unique_canonical_decoy_structures": int(
            provenance["canonical_modeled_smiles"].nunique()
        ),
        "negative_unique_gp_canonical_decoy_structures": int(
            len(provenance.drop_duplicates(["gp", "canonical_modeled_smiles"]))
        ),
        "negative_gp": int(provenance["gp"].nunique()),
        "negative_unresolved_rows": 0,
    }
    if expected_counts is not None:
        expected = {key: int(value) for key, value in expected_counts.items()}
        observed = {key: int(counts.get(key, -1)) for key in expected}
        if observed != expected:
            raise ValueError(
                f"old-training chemistry count mismatch: observed={observed}, "
                f"expected={expected}"
            )

    zinc_reuse = provenance.groupby("stable_decoy_id", sort=True).agg(
        rows=("old_row_id", "size"),
        gps=("gp", "nunique"),
        parents=("parent_active_id", "nunique"),
    )
    summary = pd.DataFrame(
        [
            ("negative_rows", len(provenance)),
            ("unique_reference_compounds", len(pmd_reference)),
            ("unique_zinc_ids", provenance["stable_decoy_id"].nunique()),
            ("unique_gp_canonical_structures", counts["negative_unique_gp_canonical_decoy_structures"]),
            ("zinc_ids_reused_across_targets", int(zinc_reuse["gps"].gt(1).sum())),
            ("rows_in_cross_target_zinc_reuse", int(zinc_reuse.loc[zinc_reuse["gps"].gt(1), "rows"].sum())),
            ("zinc_ids_reused_across_parents", int(zinc_reuse["parents"].gt(1).sum())),
            ("rows_in_cross_parent_zinc_reuse", int(zinc_reuse.loc[zinc_reuse["parents"].gt(1), "rows"].sum())),
            ("duplicate_gp_parent_zinc_assignments", 0),
        ],
        columns=["metric", "value"],
    )
    return {
        "audit": audit,
        "active_reference": active_reference,
        "pmd_reference": pmd_reference,
        "provenance": provenance,
        "availability": availability,
        "missing": missing,
        "multiplicity_summary": summary,
        "counts": counts,
    }


def refuse_nonempty_output(output_dir: Path) -> None:
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"refusing existing output path: {output_dir}")


def atomic_write_tsv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temp_path = Path(temporary)
    try:
        frame.to_csv(temp_path, sep="\t", index=False)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temp_path = Path(temporary)
    try:
        temp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def environment_report() -> dict[str, Any]:
    try:
        from rdkit import rdBase

        rdkit_version = rdBase.rdkitVersion
    except Exception:  # pragma: no cover
        rdkit_version = None
    packages: dict[str, str | None] = {}
    for package in ("pandas", "pyarrow", "rdkit"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "rdkit_version": rdkit_version,
        "packages": packages,
    }


def chemistry_policy(rdkit_version: str | None) -> dict[str, Any]:
    return {
        "training_contract_id": OLD_TRAINING_CONTRACT_ID,
        "rdkit_version": rdkit_version,
        "canonical": True,
        "isomericSmiles": True,
        "salt_stripping": False,
        "neutralization": False,
        "tautomer_normalization": False,
        "parent_selection": False,
        "preserve_stereochemistry": True,
        "positive_original_structure_field": "smiles",
        "positive_modeled_structure_input_field": "canonical_smiles",
        "negative_structure_field": "decoy_smiles",
        "negative_parent_structure_field": "canonical_smiles",
        "negative_parent_fallback_allowed": False,
        "pdbqt_structure_inference_allowed": False,
        "morgan_fingerprints": "not part of this workflow",
        "row_identity": (
            "_old_rebuild_row_offset, validated equal to _e1_original_row_index"
        ),
        "pmd_reference_unit": "globally unique canonical decoy structure",
    }


def validate_input_path(
    path: Path,
    role: str,
    expected_sha256: str | None = None,
    reject_symlink: bool = True,
) -> str:
    if reject_symlink and path.is_symlink():
        raise ValueError(f"{role} must not be a symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{role} not found: {path}")
    observed = sha256_file(path)
    if expected_sha256 and observed != expected_sha256:
        raise ValueError(
            f"{role} SHA256 mismatch: observed={observed}, expected={expected_sha256}"
        )
    return observed
