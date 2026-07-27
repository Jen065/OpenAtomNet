#!/usr/bin/env python3
"""Leakage-aware root-cause audit for the AtomNet training-set expansion study.

This program does not train models or choose checkpoints from the frozen test set.
It audits artifacts, verifies nested memmap parity, quantifies internal-split leakage,
and measures chemical-space coverage / negative-source mismatch with RDKit.

Designed for a single Imperial PBSPro CPU node. Large operations are deterministic,
capped, and their sampling denominators are saved.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import sys
import time
import traceback
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import pyarrow.dataset as pads
except Exception:  # pragma: no cover
    pads = None

try:
    from scipy import sparse
    from scipy.stats import spearmanr
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"scipy is required: {exc}")

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"scikit-learn is required: {exc}")


TARGET_ALIASES = (
    "gp", "gene_prefix", "target_gp", "target_name", "target", "target_id",
    "target_chembl_id",
)
SMILES_ALIASES = (
    "canonical_smiles", "rdkit_canonical_smiles", "canonical_smiles_rdkit",
    "isomeric_smiles", "smiles", "active_smiles", "ligand_smiles",
)
LABEL_ALIASES = ("label", "y", "y_true", "activity_label", "is_active")
FOLD_ALIASES = ("fold", "cv_fold", "split_fold", "fold_id")
SOURCE_ALIASES = ("source", "data_source", "origin", "release_source", "_merged_block")
ROW_ALIASES = ("row_i", "row_id", "sample_id", "index", "example_id")
SELECTED50_ID_COLUMN = "selected50_row_idx"
ACCEPTED_RECOVERY_RULE_VERSION = "selected50_accepted_recovery_v1"
ACCEPTED_RECOVERY_FILES = (
    "positive_recovery_accepted.tsv",
    "positive_recovery_accepted_provenance.tsv",
    "negative_recovery_accepted.tsv",
    "negative_recovery_accepted_provenance.tsv",
    "accepted_recovery_summary.json",
    "input_hashes.json",
)
SELECTED50_PROVENANCE_COLUMNS = (
    "pair_stem",
    "ligand_clean_path",
    "dock_raw_path",
    "_e1_ligand_path_resolved",
    "__source_name",
    "__source_path",
    "combined_source",
    "combined_stage2_source",
    "combined_stage3_source",
    "source",
    "sample_type",
    "matched_group_id",
    "addon_source",
    "source_memmap_dir",
    "source_row_index",
    "selected50_source_row_idx",
    "selected50_resolution_method",
)
SCORE_ALIASES = (
    "score_active", "score", "y_score", "prob_active", "probability", "p_active",
    "prediction", "pred",
)
AUC_ALIASES = ("auc", "roc_auc", "mean_auc")
ADJ_ALIASES = (
    "adjusted_logauc_001_1", "adjusted_logauc", "adjusted_log_auc",
    "adjlogauc", "adj_logauc", "mean_adjusted_logauc", "mean_adjlogauc",
)


@dataclass(frozen=True)
class DatasetPaths:
    name: str
    root: Path
    meta_json: Path
    row_meta: Path
    x_path: Path
    y_path: Path
    fold_path: Path | None


@dataclass(frozen=True)
class ChemColumns:
    target: str
    smiles: str
    label: str | None
    fold: str | None
    source: str | None


class Log:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        text = f"[{stamp}] {message}"
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        handle.write("\n")


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if path.is_dir() or suffixes.endswith(".parquet"):
        return pd.read_parquet(path, columns=list(columns) if columns else None)
    sep = "," if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz") else "\t"
    return pd.read_csv(path, sep=sep, usecols=list(columns) if columns else None, low_memory=False)


def table_columns(path: Path) -> list[str]:
    suffixes = "".join(path.suffixes).lower()
    if path.is_dir() or suffixes.endswith(".parquet"):
        if pads is not None:
            return list(pads.dataset(str(path), format="parquet").schema.names)
        return list(pd.read_parquet(path).columns)
    sep = "," if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz") else "\t"
    return list(pd.read_csv(path, sep=sep, nrows=0).columns)


def count_table_rows(path: Path) -> int:
    suffixes = "".join(path.suffixes).lower()
    if path.is_dir() or suffixes.endswith(".parquet"):
        if pads is not None:
            return int(pads.dataset(str(path), format="parquet").count_rows())
        return int(len(pd.read_parquet(path)))
    sep = "," if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz") else "\t"
    return int(sum(len(chunk) for chunk in pd.read_csv(path, sep=sep, chunksize=1_000_000)))


def resolve_column(columns: Iterable[str], aliases: Sequence[str], *, required: bool, role: str) -> str | None:
    cols = [str(c) for c in columns]
    lower = {c.lower(): c for c in cols}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    if required:
        raise KeyError(f"Could not resolve {role}; aliases={list(aliases)}, available={cols}")
    return None


def resolve_metric_column(columns: Iterable[str], aliases: Sequence[str], *, adjusted: bool) -> str | None:
    exact = resolve_column(columns, aliases, required=False, role="metric")
    if exact:
        return exact
    for col in map(str, columns):
        low = col.lower()
        if "auc" not in low:
            continue
        if adjusted and ("adjust" in low or "adj" in low) and "mean" not in low and "median" not in low:
            return col
        if not adjusted and "log" not in low and "adjust" not in low and "adj" not in low and "mean" not in low and "median" not in low:
            return col
    return None


def locate_file(root: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def dataset_paths(name: str, root: Path, require_fold: bool = True) -> DatasetPaths:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{name}: dataset directory not found: {root}")
    meta = root / "meta.json"
    row = locate_file(root, ("row_meta.parquet", "row_meta.tsv.gz", "row_meta.tsv", "row_meta.csv.gz", "row_meta.csv"))
    if not meta.is_file():
        raise FileNotFoundError(f"{name}: missing {meta}")
    if row is None:
        raise FileNotFoundError(f"{name}: missing row_meta parquet/TSV/CSV under {root}")
    x = locate_file(root, ("X.uint8.memmap", "X.float32.memmap", "X.float16.memmap"))
    y = locate_file(root, ("y.int64.memmap", "y.int8.memmap", "y.uint8.memmap"))
    fold = locate_file(root, ("fold.int8.memmap", "fold.int64.memmap"))
    if x is None:
        raise FileNotFoundError(f"{name}: no X.*.memmap found under {root}")
    if y is None:
        raise FileNotFoundError(f"{name}: no y.*.memmap found under {root}")
    if require_fold and fold is None:
        raise FileNotFoundError(f"{name}: no fold memmap found under {root}")
    return DatasetPaths(name, root, meta, row, x, y, fold)


def read_meta(ds: DatasetPaths) -> dict[str, Any]:
    with ds.meta_json.open(encoding="utf-8") as handle:
        obj = json.load(handle)
    if "n_samples" not in obj or "sample_shape" not in obj:
        raise ValueError(f"{ds.name}: meta.json lacks n_samples/sample_shape")
    return obj


def dtype_from_name(path: Path, meta: Mapping[str, Any], key: str) -> np.dtype:
    if key in meta:
        return np.dtype(str(meta[key]))
    low = path.name.lower()
    for token in ("float32", "float16", "uint8", "int64", "int8"):
        if token in low:
            return np.dtype(token)
    raise ValueError(f"Cannot infer dtype for {path}")


def expected_bytes(n: int, shape: Sequence[int], dtype: np.dtype) -> int:
    return int(n * int(np.prod(shape, dtype=np.int64)) * dtype.itemsize)


def memmap_1d(path: Path, dtype: np.dtype, n: int) -> np.memmap:
    return np.memmap(path, mode="r", dtype=dtype, shape=(n,))


def memmap_x(path: Path, dtype: np.dtype, n: int, shape: Sequence[int]) -> np.memmap:
    return np.memmap(path, mode="r", dtype=dtype, shape=(n, *map(int, shape)))


def normalize_labels(values: np.ndarray | pd.Series) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite labels found")
    ints = arr.astype(np.int8)
    if not set(np.unique(ints)).issubset({0, 1}):
        raise ValueError(f"Labels are not binary: {np.unique(ints)[:20]}")
    return ints


def load_chem_table(ds: DatasetPaths, meta: Mapping[str, Any], log: Log) -> tuple[pd.DataFrame, ChemColumns]:
    cols = table_columns(ds.row_meta)
    target = resolve_column(cols, TARGET_ALIASES, required=True, role=f"{ds.name} target")
    smiles = resolve_column(cols, SMILES_ALIASES, required=True, role=f"{ds.name} SMILES")
    label = resolve_column(cols, LABEL_ALIASES, required=False, role=f"{ds.name} label")
    fold = resolve_column(cols, FOLD_ALIASES, required=False, role=f"{ds.name} fold")
    source = resolve_column(cols, SOURCE_ALIASES, required=False, role=f"{ds.name} source")
    needed = [target, smiles]
    for col in (label, fold, source):
        if col and col not in needed:
            needed.append(col)
    log(f"Reading {ds.name} row metadata columns: {needed}")
    df = read_table(ds.row_meta, needed)
    n = int(meta["n_samples"])
    if len(df) != n:
        raise ValueError(f"{ds.name}: row_meta rows={len(df)} but meta n_samples={n}")
    df = df.rename(columns={target: "target", smiles: "raw_smiles"})
    if label:
        df["label"] = normalize_labels(df[label])
    else:
        ydtype = dtype_from_name(ds.y_path, meta, "y_dtype")
        df["label"] = normalize_labels(np.asarray(memmap_1d(ds.y_path, ydtype, n)))
    if fold:
        df["fold"] = pd.to_numeric(df[fold], errors="raise").astype(np.int16)
    elif ds.fold_path:
        fdtype = dtype_from_name(ds.fold_path, meta, "fold_dtype")
        df["fold"] = np.asarray(memmap_1d(ds.fold_path, fdtype, n), dtype=np.int16)
    else:
        df["fold"] = -1
    if source:
        df["source"] = df[source].astype("string").fillna("<MISSING>")
    else:
        df["source"] = ds.name
    df["target"] = df["target"].astype("string").str.strip()
    df["raw_smiles"] = df["raw_smiles"].astype("string").str.strip()
    df["row_position"] = np.arange(n, dtype=np.int64)
    return df[["row_position", "target", "raw_smiles", "label", "fold", "source"]], ChemColumns(
        target=target, smiles=smiles, label=label, fold=fold, source=source
    )


def load_test_manifest(test_root: Path, log: Log) -> tuple[pd.DataFrame, Path]:
    candidates = (
        test_root / "selected50_manifest.tsv.gz",
        test_root / "selected50_manifest.tsv",
        test_root / "row_meta.parquet",
    )
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"No selected50 manifest under {test_root}")
    cols = table_columns(path)
    target = resolve_column(cols, TARGET_ALIASES, required=True, role="test target")
    label = resolve_column(cols, LABEL_ALIASES, required=True, role="test label")
    required = (
        SELECTED50_ID_COLUMN,
        "canonical_smiles",
        "smiles",
        "zinc_id",
        "decoy_smiles",
        "compound_chembl_id",
    )
    missing = [col for col in required if col not in cols]
    if missing:
        raise KeyError(f"Frozen selected50 manifest lacks required chemistry columns: {missing}")
    needed = [target, label, *required]
    needed.extend(col for col in SELECTED50_PROVENANCE_COLUMNS if col in cols)
    needed = list(dict.fromkeys(needed))
    log(f"Reading frozen test manifest {path} columns: {needed}")
    df = read_table(path, needed).rename(columns={target: "target", label: "label"})
    df["label"] = normalize_labels(df["label"])
    df["target"] = df["target"].astype("string").str.strip()
    stable_id = df[SELECTED50_ID_COLUMN]
    if stable_id.isna().any():
        raise ValueError(
            f"{SELECTED50_ID_COLUMN} contains {int(stable_id.isna().sum())} null values"
        )
    duplicate_ids = int(stable_id.duplicated().sum())
    if duplicate_ids:
        raise ValueError(
            f"{SELECTED50_ID_COLUMN} is not unique: {duplicate_ids} duplicate rows"
        )
    df["row_i"] = stable_id
    df["original_active_smiles"] = df["smiles"].astype("string").str.strip()
    df["declared_active_canonical_smiles"] = (
        df["canonical_smiles"].astype("string").str.strip()
    )
    df["original_decoy_smiles"] = df["decoy_smiles"].astype("string").str.strip()
    df["parent_active_id"] = df["compound_chembl_id"].astype("string").str.strip()
    df["parent_canonical_smiles"] = (
        df["canonical_smiles"].astype("string").str.strip()
    )
    positive = df["label"].eq(1)
    active_input = df["declared_active_canonical_smiles"].where(
        df["declared_active_canonical_smiles"].notna()
        & df["declared_active_canonical_smiles"].ne(""),
        df["original_active_smiles"],
    )
    df["raw_smiles"] = active_input.where(positive, df["original_decoy_smiles"])
    df["stable_compound_id"] = df["compound_chembl_id"].where(
        positive, df["zinc_id"]
    )
    df["chemistry_class"] = np.where(positive, "active", "decoy")
    df["structure_source_field"] = np.where(
        positive & df["declared_active_canonical_smiles"].notna()
        & df["declared_active_canonical_smiles"].ne(""),
        "canonical_smiles",
        np.where(positive, "smiles", "decoy_smiles"),
    )
    df["resolution_method"] = np.where(
        positive & df["declared_active_canonical_smiles"].notna()
        & df["declared_active_canonical_smiles"].ne(""),
        "direct_canonical_smiles",
        np.where(
            positive,
            "original_smiles_rdkit_canonicalized",
            "direct_decoy_smiles",
        ),
    )
    df["recovery_source_path"] = pd.NA
    df["recovery_source_row"] = pd.NA
    df["reference_multiplicity"] = 1
    df["canonical_agreement_count"] = 1
    df["structure_missing_reason"] = ""
    df.loc[
        positive & (df["raw_smiles"].isna() | df["raw_smiles"].eq("")),
        "structure_missing_reason",
    ] = "missing_active_smiles_and_canonical_smiles"
    df.loc[
        ~positive & (df["raw_smiles"].isna() | df["raw_smiles"].eq("")),
        "structure_missing_reason",
    ] = "missing_decoy_smiles_no_parent_fallback"
    if "source" not in df:
        df["source"] = np.where(positive, "test_active", "test_decoy")
    else:
        df["source"] = df["source"].astype("string").fillna(
            pd.Series(np.where(positive, "test_active", "test_decoy"), index=df.index)
        )
    output = [
        SELECTED50_ID_COLUMN,
        "row_i",
        "target",
        "raw_smiles",
        "label",
        "chemistry_class",
        "structure_source_field",
        "structure_missing_reason",
        "resolution_method",
        "recovery_source_path",
        "recovery_source_row",
        "reference_multiplicity",
        "canonical_agreement_count",
        "stable_compound_id",
        "original_active_smiles",
        "declared_active_canonical_smiles",
        "zinc_id",
        "decoy_smiles",
        "original_decoy_smiles",
        "compound_chembl_id",
        "parent_active_id",
        "parent_canonical_smiles",
    ]
    output.extend(col for col in SELECTED50_PROVENANCE_COLUMNS if col in df)
    return df[list(dict.fromkeys(output))], path


def _rdkit_canonical_isomeric(raw: Any) -> str | None:
    if pd.isna(raw) or not str(raw).strip():
        return None
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError("RDKit is required") from exc
    mol = Chem.MolFromSmiles(str(raw).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _normalized_identifier(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\.0$", "", str(value).strip())


def _nonempty_text(value: Any) -> bool:
    return not pd.isna(value) and bool(str(value).strip())


def _atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, sep="\t", index=False, lineterminator="\n")
    temporary.replace(path)


def _approved_negative_recovery_source() -> str:
    return str(
        (
            Path(__file__).resolve().parents[2]
            / "docking/reports/dockable_decoys_manifest_selected30_READY_v2_checkpoint.tsv"
        ).resolve()
    )


def _recovery_query_frames(test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = test["raw_smiles"].isna() | test["raw_smiles"].astype(
        "string"
    ).str.strip().eq("")
    positive = test.loc[missing & test["label"].eq(1)].copy()
    negative = test.loc[missing & test["label"].eq(0)].copy()
    if len(positive) != 16 or len(negative) != 202:
        raise ValueError(
            "Frozen unresolved recovery-query count mismatch: "
            f"positive={len(positive)}, negative={len(negative)}"
        )
    return positive, negative


def _evidence_identity(
    row: pd.Series,
    query_columns: Sequence[str],
    raw_smiles_column: str,
) -> tuple[str, ...]:
    """Identity: frozen query key, source path/row, raw SMILES, and status."""
    return tuple(
        _normalized_identifier(row[column])
        for column in (
            *query_columns,
            "matched_path",
            "matched_source_row",
            raw_smiles_column,
            "proposed_resolution_status",
        )
    )


def _accepted_evidence_identity(
    row: pd.Series,
    query_columns: Sequence[str],
    raw_smiles_column: str,
) -> tuple[str, ...]:
    """Recompute an accepted identity from provenance fields, never its declaration."""
    return tuple(
        _normalized_identifier(row[column])
        for column in (
            *query_columns,
            "matched_path",
            "matched_source_row",
            raw_smiles_column,
            "status",
        )
    )


def _validate_accepted_provenance_identities(
    provenance: pd.DataFrame,
    name: str,
    query_columns: Sequence[str],
    raw_smiles_column: str,
) -> pd.Series:
    recomputed = provenance.apply(
        lambda row: _accepted_evidence_identity(
            row, query_columns, raw_smiles_column
        ),
        axis=1,
    )
    declared = provenance["evidence_identity"].astype("string")
    expected = recomputed.map(lambda value: json.dumps(value, separators=(",", ":")))
    if declared.isna().any() or not declared.eq(expected).all():
        raise ValueError(f"{name} accepted provenance identity mismatch")
    if recomputed.duplicated().any():
        raise ValueError(f"Duplicate {name} accepted provenance identity")
    return recomputed


def materialize_selected50_accepted_recovery(
    manifest_path: Path,
    candidate_dir: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Materialize deterministic accepted evidence from broad search inventories."""
    from rdkit import rdBase

    manifest_path = Path(manifest_path).expanduser().resolve()
    candidate_dir = Path(candidate_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    implementation_path = Path(implementation_path).expanduser().resolve()
    positive_path = candidate_dir / "positive_recovery_candidates.tsv"
    negative_path = candidate_dir / "negative_recovery_candidates.tsv"
    search_summary_path = candidate_dir / "search_summary.json"
    inputs = (manifest_path, positive_path, negative_path, search_summary_path)
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(
                f"Materialization output exists and is not a directory: {output_dir}"
            )
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing nonempty materialization output directory: {output_dir}"
            )
    else:
        output_dir.mkdir(parents=True)

    test, resolved_manifest = load_test_manifest(manifest_path.parent, Log(output_dir / ".materialize.log"))
    if resolved_manifest.resolve() != manifest_path:
        raise ValueError(
            f"Resolved manifest {resolved_manifest} does not equal requested {manifest_path}"
        )
    test, _ = apply_selected50_structure_recovery(test, None)
    positive_queries, negative_queries = _recovery_query_frames(test)
    positives = pd.read_csv(positive_path, sep="\t", dtype="string")
    negatives = pd.read_csv(negative_path, sep="\t", dtype="string")
    with search_summary_path.open(encoding="utf-8") as handle:
        search_results = json.load(handle).get("results", {})
    expected_search_results = {
        "positives_recovered": 7,
        "positives_unresolved": 9,
        "positives_conflicting": 0,
        "negatives_recovered": 202,
        "negatives_unresolved": 0,
        "negatives_conflicting": 0,
    }
    observed_search_results = {
        key: int(search_results.get(key, -1)) for key in expected_search_results
    }
    if observed_search_results != expected_search_results:
        raise ValueError(
            "Historical search-summary count mismatch: "
            f"observed={observed_search_results}, expected={expected_search_results}"
        )

    required_positive = {
        SELECTED50_ID_COLUMN, "gp", "compound_chembl_id", "matched_path",
        "matched_source_row", "raw_smiles", "canonicalized_smiles", "parse_status",
        "structure_field", "proposed_resolution_status", "conflict_status",
    }
    required_negative = {
        SELECTED50_ID_COLUMN, "gp", "compound_chembl_id", "zinc_id",
        "matched_path", "matched_source_row", "decoy_smiles",
        "canonicalized_decoy_smiles", "parse_status", "structure_field",
        "exact_pair_match", "proposed_resolution_status", "conflict_status",
    }
    for name, frame, required in (
        ("positive", positives, required_positive),
        ("negative", negatives, required_negative),
    ):
        absent = sorted(required - set(frame.columns))
        if absent:
            raise KeyError(f"Historical {name} candidate inventory lacks columns: {absent}")

    positive_lookup = {
        _normalized_identifier(row[SELECTED50_ID_COLUMN]): row
        for _, row in positive_queries.iterrows()
    }
    positive_rows: list[dict[str, Any]] = []
    positive_provenance: list[dict[str, Any]] = []
    seen_positive_queries: set[str] = set()
    for stable_id, group in positives.groupby(
        positives[SELECTED50_ID_COLUMN].map(_normalized_identifier), sort=True
    ):
        if stable_id not in positive_lookup:
            raise ValueError(f"Extra positive candidate query: {stable_id}")
        query = positive_lookup[stable_id]
        expected_compound = _normalized_identifier(query["parent_active_id"])
        if set(group["gp"].map(_normalized_identifier)) != {
            _normalized_identifier(query["target"])
        }:
            raise ValueError(f"Positive candidate GP conflict for {stable_id}")
        if set(group["compound_chembl_id"].map(_normalized_identifier)) != {
            expected_compound
        }:
            raise ValueError(f"Positive candidate compound conflict for {stable_id}")
        statuses = set(group["proposed_resolution_status"].dropna())
        if statuses not in ({"RECOVERED"}, {"UNRESOLVED"}):
            raise ValueError(f"Incompatible positive statuses for {stable_id}: {statuses}")
        status = next(iter(statuses))
        if status == "UNRESOLVED":
            if len(group) != 1:
                raise ValueError(f"Duplicate unresolved positive query: {stable_id}")
            row = group.iloc[0]
            if (
                row["parse_status"] != "NO_MATCH"
                or _nonempty_text(row["matched_path"])
                or _nonempty_text(row["matched_source_row"])
                or _nonempty_text(row["raw_smiles"])
                or _nonempty_text(row["canonicalized_smiles"])
                or _nonempty_text(row["structure_field"])
                or row["conflict_status"] != "NONE"
            ):
                raise ValueError(f"Inconsistent unresolved positive evidence: {stable_id}")
            canonical = ""
            multiplicity = 0
        else:
            if (
                not group["parse_status"].eq("PASS").all()
                or not group["conflict_status"].eq("NONE").all()
                or not group["structure_field"].isin({"canonical_smiles", "smiles"}).all()
                or not group["matched_path"].map(_nonempty_text).all()
                or not group["matched_source_row"].map(_nonempty_text).all()
            ):
                raise ValueError(f"Inconsistent recovered positive evidence: {stable_id}")
            identities = group.apply(
                lambda row: _evidence_identity(
                    row, (SELECTED50_ID_COLUMN, "gp", "compound_chembl_id"), "raw_smiles"
                ),
                axis=1,
            )
            if identities.duplicated().any():
                raise ValueError(f"Duplicate positive evidence identity: {stable_id}")
            generated = group["raw_smiles"].map(_rdkit_canonical_isomeric)
            declared = group["canonicalized_smiles"].astype("string").str.strip()
            canonical_values = sorted(set(generated.dropna()))
            if (
                len(canonical_values) != 1
                or not generated.astype("string").eq(declared).all()
            ):
                raise ValueError(f"Positive evidence identity conflict for {stable_id}")
            canonical = canonical_values[0]
            multiplicity = len(group)
            for (_, row), evidence_id in zip(group.iterrows(), identities):
                positive_provenance.append(
                    {
                        SELECTED50_ID_COLUMN: stable_id,
                        "gp": _normalized_identifier(query["target"]),
                        "compound_chembl_id": expected_compound,
                        "matched_path": str(row["matched_path"]).strip(),
                        "matched_source_row": _normalized_identifier(row["matched_source_row"]),
                        "raw_smiles": str(row["raw_smiles"]).strip(),
                        "canonical_smiles": canonical,
                        "structure_field": str(row["structure_field"]).strip(),
                        "status": "RECOVERED",
                        "evidence_identity": json.dumps(evidence_id, separators=(",", ":")),
                    }
                )
        positive_rows.append(
            {
                SELECTED50_ID_COLUMN: stable_id,
                "gp": _normalized_identifier(query["target"]),
                "label": 1,
                "compound_chembl_id": expected_compound,
                "status": status,
                "canonical_smiles": canonical,
                "resolution_method": (
                    "historical_exact_compound_id" if status == "RECOVERED" else "unresolved"
                ),
                "reference_multiplicity": multiplicity,
                "canonical_agreement_count": multiplicity,
            }
        )
        seen_positive_queries.add(stable_id)
    if seen_positive_queries != set(positive_lookup):
        raise ValueError(
            "Missing positive candidate queries: "
            f"{sorted(set(positive_lookup) - seen_positive_queries)}"
        )

    approved_source = _approved_negative_recovery_source()
    negative_lookup = {
        _normalized_identifier(row[SELECTED50_ID_COLUMN]): row
        for _, row in negative_queries.iterrows()
    }
    negative_stable_ids = negatives[SELECTED50_ID_COLUMN].map(
        _normalized_identifier
    )
    negative_keys = list(
        zip(
            negatives["gp"].map(_normalized_identifier),
            negatives["compound_chembl_id"].map(_normalized_identifier),
            negatives["zinc_id"].map(_normalized_identifier),
        )
    )
    expected_negative_keys = {
        stable_id: (
            _normalized_identifier(row["target"]),
            _normalized_identifier(row["parent_active_id"]),
            _normalized_identifier(row["zinc_id"]),
        )
        for stable_id, row in negative_lookup.items()
    }
    wrong_query = pd.Series(
        [
            stable_id not in expected_negative_keys
            or expected_negative_keys[stable_id] != key
            for stable_id, key in zip(negative_stable_ids, negative_keys)
        ],
        index=negatives.index,
    )
    candidate_identities = negatives.apply(
        lambda row: _evidence_identity(
            row,
            (SELECTED50_ID_COLUMN, "gp", "compound_chembl_id", "zinc_id"),
            "decoy_smiles",
        ),
        axis=1,
    )
    duplicate_identity = candidate_identities.duplicated(keep=False)
    generated_candidate_smiles = negatives["decoy_smiles"].map(
        _rdkit_canonical_isomeric
    )
    missing_or_invalid = generated_candidate_smiles.isna()
    unexpected_status = ~(
        negatives["proposed_resolution_status"].eq("RECOVERED")
        & negatives["conflict_status"].eq("NONE")
        & negatives["parse_status"].eq("PASS")
    )
    approved = negatives["matched_path"].astype("string").str.strip().eq(
        approved_source
    )
    exact_value = negatives["exact_pair_match"].astype("string").str.lower()
    exact = exact_value.eq("true")
    non_exact = exact_value.eq("false")
    unassigned = pd.Series(True, index=negatives.index)
    selection_reason = pd.Series("", index=negatives.index, dtype="string")
    reason_masks = (
        ("wrong_frozen_query_key", wrong_query),
        ("duplicate_evidence_identity", duplicate_identity),
        ("missing_or_invalid_structure", missing_or_invalid),
        ("unexpected_status_or_conflict", unexpected_status),
        ("accepted_ready_v2_exact_pair", approved & exact),
        ("approved_ready_v2_non_exact_pair", approved & non_exact),
        ("exact_pair_non_approved_source", ~approved & exact),
        ("non_approved_source_non_exact_pair", ~approved & non_exact),
    )
    for reason, mask in reason_masks:
        selected = unassigned & mask
        selection_reason.loc[selected] = reason
        unassigned.loc[selected] = False
    selection_reason.loc[unassigned] = "other_or_unclassified"
    reason_counts = {
        reason: int(selection_reason.eq(reason).sum())
        for reason, _ in reason_masks
    }
    reason_counts["other_or_unclassified"] = int(unassigned.sum())
    reason_counts["total"] = int(sum(reason_counts.values()))
    if reason_counts["total"] != len(negatives):
        raise RuntimeError(
            "Negative candidate selection reasons do not reconcile: "
            f"{reason_counts['total']} != {len(negatives)}"
        )
    if reason_counts["other_or_unclassified"]:
        raise ValueError(
            "Negative candidate selection contains unclassified rows: "
            f"{reason_counts['other_or_unclassified']}"
        )
    accepted_mask = selection_reason.eq("accepted_ready_v2_exact_pair")
    accepted_negatives = negatives.loc[accepted_mask].copy()
    negative_rows: list[dict[str, Any]] = []
    negative_provenance: list[dict[str, Any]] = []
    seen_negative_queries: set[str] = set()
    for stable_id, group in accepted_negatives.groupby(
        accepted_negatives[SELECTED50_ID_COLUMN].map(_normalized_identifier), sort=True
    ):
        if stable_id not in negative_lookup:
            raise ValueError(f"Extra accepted negative query: {stable_id}")
        query = negative_lookup[stable_id]
        expected = (
            _normalized_identifier(query["target"]),
            _normalized_identifier(query["parent_active_id"]),
            _normalized_identifier(query["zinc_id"]),
        )
        observed = set(
            zip(
                group["gp"].map(_normalized_identifier),
                group["compound_chembl_id"].map(_normalized_identifier),
                group["zinc_id"].map(_normalized_identifier),
            )
        )
        if observed != {expected}:
            raise ValueError(f"Negative candidate GP/parent/zinc conflict for {stable_id}")
        if (
            not group["parse_status"].eq("PASS").all()
            or not group["conflict_status"].eq("NONE").all()
            or not group["structure_field"].eq(
                "fourth_headerless_field_declared_smiles"
            ).all()
        ):
            raise ValueError(f"Inconsistent accepted negative evidence: {stable_id}")
        identities = group.apply(
            lambda row: _evidence_identity(
                row,
                (SELECTED50_ID_COLUMN, "gp", "compound_chembl_id", "zinc_id"),
                "decoy_smiles",
            ),
            axis=1,
        )
        if identities.duplicated().any():
            raise ValueError(f"Duplicate negative evidence identity: {stable_id}")
        generated = group["decoy_smiles"].map(_rdkit_canonical_isomeric)
        declared = group["canonicalized_decoy_smiles"].astype("string").str.strip()
        canonical_values = sorted(set(generated.dropna()))
        if len(canonical_values) != 1 or not generated.astype("string").eq(declared).all():
            raise ValueError(f"Negative evidence identity conflict for {stable_id}")
        canonical = canonical_values[0]
        for (_, row), evidence_id in zip(group.iterrows(), identities):
            negative_provenance.append(
                {
                    SELECTED50_ID_COLUMN: stable_id,
                    "gp": expected[0],
                    "parent_compound_chembl_id": expected[1],
                    "zinc_id": expected[2],
                    "matched_path": str(row["matched_path"]).strip(),
                    "matched_source_row": _normalized_identifier(row["matched_source_row"]),
                    "raw_decoy_smiles": str(row["decoy_smiles"]).strip(),
                    "canonical_decoy_smiles": canonical,
                    "structure_field": str(row["structure_field"]).strip(),
                    "status": "RECOVERED",
                    "evidence_identity": json.dumps(evidence_id, separators=(",", ":")),
                }
            )
        negative_rows.append(
            {
                SELECTED50_ID_COLUMN: stable_id,
                "gp": expected[0],
                "label": 0,
                "parent_compound_chembl_id": expected[1],
                "zinc_id": expected[2],
                "status": "RECOVERED",
                "canonical_decoy_smiles": canonical,
                "resolution_method": "historical_exact_gp_parent_zinc",
                "reference_multiplicity": len(group),
                "canonical_agreement_count": len(group),
            }
        )
        seen_negative_queries.add(stable_id)
    if seen_negative_queries != set(negative_lookup):
        raise ValueError(
            "Missing accepted negative queries: "
            f"{sorted(set(negative_lookup) - seen_negative_queries)}"
        )

    positive_accepted = pd.DataFrame(positive_rows).sort_values(
        SELECTED50_ID_COLUMN, kind="stable"
    )
    positive_provenance_frame = pd.DataFrame(positive_provenance).sort_values(
        [SELECTED50_ID_COLUMN, "matched_path", "matched_source_row"], kind="stable"
    )
    negative_accepted = pd.DataFrame(negative_rows).sort_values(
        SELECTED50_ID_COLUMN, kind="stable"
    )
    negative_provenance_frame = pd.DataFrame(negative_provenance).sort_values(
        [SELECTED50_ID_COLUMN, "matched_path", "matched_source_row"], kind="stable"
    )
    positive_status_counts = positive_accepted["status"].value_counts().to_dict()
    if len(positive_accepted) != 16 or positive_status_counts != {
        "UNRESOLVED": 9, "RECOVERED": 7
    }:
        raise ValueError(f"Positive accepted count mismatch: {positive_status_counts}")
    if len(negative_accepted) != 202 or not negative_accepted["status"].eq(
        "RECOVERED"
    ).all():
        raise ValueError("Negative accepted count mismatch")

    output_frames = {
        "positive_recovery_accepted.tsv": positive_accepted,
        "positive_recovery_accepted_provenance.tsv": positive_provenance_frame,
        "negative_recovery_accepted.tsv": negative_accepted,
        "negative_recovery_accepted_provenance.tsv": negative_provenance_frame,
    }
    for name, frame in output_frames.items():
        _atomic_tsv(frame, output_dir / name)
    hashes = {
        "selection_rule_version": ACCEPTED_RECOVERY_RULE_VERSION,
        "frozen_selected50_manifest": {
            "path": str(manifest_path), "sha256": sha256_file(manifest_path)
        },
        "positive_candidate_inventory": {
            "path": str(positive_path), "sha256": sha256_file(positive_path)
        },
        "negative_candidate_inventory": {
            "path": str(negative_path), "sha256": sha256_file(negative_path)
        },
        "search_summary": {
            "path": str(search_summary_path), "sha256": sha256_file(search_summary_path)
        },
        "materialization_implementation": {
            "launcher": {
                "path": str(implementation_path),
                "sha256": sha256_file(implementation_path),
            },
            "core": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
        },
        "accepted_outputs": {
            name: sha256_file(output_dir / name) for name in output_frames
        },
    }
    summary = {
        "selection_rule_version": ACCEPTED_RECOVERY_RULE_VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "approved_negative_source": approved_source,
        "positive_query_rows": len(positive_accepted),
        "positive_recovered": int(positive_accepted["status"].eq("RECOVERED").sum()),
        "positive_unresolved": int(positive_accepted["status"].eq("UNRESOLVED").sum()),
        "positive_raw_candidate_count": len(positives),
        "positive_accepted_raw_reference_count": len(positive_provenance_frame),
        "positive_accepted_unique_provenance_count": len(positive_provenance_frame),
        "positive_nonaccepted_candidate_count": len(positives) - len(positive_provenance_frame) - 9,
        "positive_inventory_reconciliation": {
            "recovered_provenance_rows": len(positive_provenance_frame),
            "recovered_queries": int(
                positive_accepted["status"].eq("RECOVERED").sum()
            ),
            "unresolved_queries": int(
                positive_accepted["status"].eq("UNRESOLVED").sum()
            ),
            "total_queries": len(positive_accepted),
        },
        "negative_query_rows": len(negative_accepted),
        "negative_recovered": len(negative_accepted),
        "negative_unresolved": 0,
        "conflicts": 0,
        "negative_raw_candidate_count": len(negatives),
        "negative_accepted_raw_reference_count": len(negative_provenance_frame),
        "negative_accepted_unique_provenance_count": len(negative_provenance_frame),
        "negative_nonaccepted_candidate_count": len(negatives) - len(negative_provenance_frame),
        "negative_candidate_selection_reasons": reason_counts,
        "selection_reasons": {
            "positive": "RECOVERED references parse and agree; one explicit UNRESOLVED row otherwise",
            "negative": "exact_pair_match=true and approved READY-v2 source with exact frozen GP+parent+ZINC key",
        },
    }
    json_dump(summary, output_dir / "accepted_recovery_summary.json")
    hashes["accepted_outputs"]["accepted_recovery_summary.json"] = sha256_file(
        output_dir / "accepted_recovery_summary.json"
    )
    json_dump(hashes, output_dir / "input_hashes.json")
    (output_dir / ".materialize.log").unlink(missing_ok=True)
    return summary


def _validate_accepted_recovery_hashes(
    audit_dir: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    hashes_path = audit_dir / "input_hashes.json"
    summary_path = audit_dir / "accepted_recovery_summary.json"
    for path in (
        hashes_path,
        summary_path,
        *(audit_dir / name for name in ACCEPTED_RECOVERY_FILES[:4]),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Accepted recovery evidence missing: {path}")
    with hashes_path.open(encoding="utf-8") as handle:
        hashes = json.load(handle)
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if hashes.get("selection_rule_version") != ACCEPTED_RECOVERY_RULE_VERSION:
        raise ValueError("Accepted recovery selection-rule version mismatch")
    if summary.get("selection_rule_version") != ACCEPTED_RECOVERY_RULE_VERSION:
        raise ValueError("Accepted recovery summary selection-rule version mismatch")
    expected_summary = {
        "positive_query_rows": 16,
        "positive_recovered": 7,
        "positive_unresolved": 9,
        "negative_query_rows": 202,
        "negative_recovered": 202,
        "negative_unresolved": 0,
        "conflicts": 0,
    }
    observed_summary = {key: int(summary.get(key, -1)) for key in expected_summary}
    if observed_summary != expected_summary:
        raise ValueError(
            "Accepted recovery summary count mismatch: "
            f"observed={observed_summary}, expected={expected_summary}"
        )
    if summary.get("approved_negative_source") != _approved_negative_recovery_source():
        raise ValueError("Accepted recovery approved-source mismatch")

    checks: list[tuple[str, Path, str]] = [
        (
            "frozen selected50 manifest",
            Path(manifest_path).expanduser().resolve(),
            hashes["frozen_selected50_manifest"]["sha256"],
        ),
        (
            "positive candidate inventory",
            Path(hashes["positive_candidate_inventory"]["path"]),
            hashes["positive_candidate_inventory"]["sha256"],
        ),
        (
            "negative candidate inventory",
            Path(hashes["negative_candidate_inventory"]["path"]),
            hashes["negative_candidate_inventory"]["sha256"],
        ),
        (
            "search summary",
            Path(hashes["search_summary"]["path"]),
            hashes["search_summary"]["sha256"],
        ),
    ]
    for component, record in hashes["materialization_implementation"].items():
        checks.append(
            (
                f"materialization implementation {component}",
                Path(record["path"]),
                record["sha256"],
            )
        )
    for name, path, expected_hash in checks:
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Accepted recovery {name} hash mismatch: {path}")
    for name, expected_hash in hashes["accepted_outputs"].items():
        path = audit_dir / name
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Accepted recovery output hash mismatch: {path}")
    return summary


def _load_and_validate_accepted_recovery(
    out: pd.DataFrame,
    audit_dir: Path,
    manifest_path: Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load only frozen accepted query/provenance tables and apply them fail-closed."""
    _validate_accepted_recovery_hashes(audit_dir, manifest_path)
    positive_path = audit_dir / "positive_recovery_accepted.tsv"
    positive_provenance_path = audit_dir / "positive_recovery_accepted_provenance.tsv"
    negative_path = audit_dir / "negative_recovery_accepted.tsv"
    negative_provenance_path = audit_dir / "negative_recovery_accepted_provenance.tsv"
    positives = pd.read_csv(positive_path, sep="\t", dtype="string")
    positive_provenance = pd.read_csv(
        positive_provenance_path, sep="\t", dtype="string"
    )
    negatives = pd.read_csv(negative_path, sep="\t", dtype="string")
    negative_provenance = pd.read_csv(
        negative_provenance_path, sep="\t", dtype="string"
    )
    required_positive = {
        SELECTED50_ID_COLUMN, "gp", "label", "compound_chembl_id", "status",
        "canonical_smiles", "resolution_method", "reference_multiplicity",
        "canonical_agreement_count",
    }
    required_positive_provenance = {
        SELECTED50_ID_COLUMN, "gp", "compound_chembl_id", "matched_path",
        "matched_source_row", "raw_smiles", "canonical_smiles", "structure_field",
        "status", "evidence_identity",
    }
    required_negative = {
        SELECTED50_ID_COLUMN, "gp", "label", "parent_compound_chembl_id",
        "zinc_id", "status", "canonical_decoy_smiles", "resolution_method",
        "reference_multiplicity", "canonical_agreement_count",
    }
    required_negative_provenance = {
        SELECTED50_ID_COLUMN, "gp", "parent_compound_chembl_id", "zinc_id",
        "matched_path", "matched_source_row", "raw_decoy_smiles",
        "canonical_decoy_smiles", "structure_field", "status", "evidence_identity",
    }
    for name, frame, required in (
        ("positive accepted", positives, required_positive),
        ("positive accepted provenance", positive_provenance, required_positive_provenance),
        ("negative accepted", negatives, required_negative),
        ("negative accepted provenance", negative_provenance, required_negative_provenance),
    ):
        absent = sorted(required - set(frame.columns))
        if absent:
            raise KeyError(f"{name} table lacks columns: {absent}")

    positive_queries, negative_queries = _recovery_query_frames(out)
    expected_positive = {
        (
            _normalized_identifier(row[SELECTED50_ID_COLUMN]),
            _normalized_identifier(row["target"]),
            _normalized_identifier(row["parent_active_id"]),
        )
        for _, row in positive_queries.iterrows()
    }
    observed_positive = set(
        zip(
            positives[SELECTED50_ID_COLUMN].map(_normalized_identifier),
            positives["gp"].map(_normalized_identifier),
            positives["compound_chembl_id"].map(_normalized_identifier),
        )
    )
    if positives[SELECTED50_ID_COLUMN].map(_normalized_identifier).duplicated().any():
        raise ValueError("Duplicate positive accepted query")
    if observed_positive != expected_positive:
        raise ValueError(
            "Positive accepted query-set mismatch: "
            f"missing={sorted(expected_positive - observed_positive)}, "
            f"extra={sorted(observed_positive - expected_positive)}"
        )
    if not pd.to_numeric(positives["label"], errors="coerce").eq(1).all():
        raise ValueError("Positive accepted label conflict")
    positive_status = positives["status"].value_counts().to_dict()
    if positive_status != {"UNRESOLVED": 9, "RECOVERED": 7}:
        raise ValueError(f"Positive accepted status mismatch: {positive_status}")

    expected_negative = {
        (
            _normalized_identifier(row[SELECTED50_ID_COLUMN]),
            _normalized_identifier(row["target"]),
            _normalized_identifier(row["parent_active_id"]),
            _normalized_identifier(row["zinc_id"]),
        )
        for _, row in negative_queries.iterrows()
    }
    observed_negative = set(
        zip(
            negatives[SELECTED50_ID_COLUMN].map(_normalized_identifier),
            negatives["gp"].map(_normalized_identifier),
            negatives["parent_compound_chembl_id"].map(_normalized_identifier),
            negatives["zinc_id"].map(_normalized_identifier),
        )
    )
    if negatives[SELECTED50_ID_COLUMN].map(_normalized_identifier).duplicated().any():
        raise ValueError("Duplicate negative accepted query")
    if observed_negative != expected_negative:
        raise ValueError(
            "Negative accepted query-set mismatch: "
            f"missing={sorted(expected_negative - observed_negative)}, "
            f"extra={sorted(observed_negative - expected_negative)}"
        )
    if (
        not pd.to_numeric(negatives["label"], errors="coerce").eq(0).all()
        or not negatives["status"].eq("RECOVERED").all()
        or len(negatives) != 202
    ):
        raise ValueError("Negative accepted status or label mismatch")

    if not positive_provenance["status"].eq("RECOVERED").all():
        raise ValueError("Unexpected positive accepted provenance status")
    if not negative_provenance["status"].eq("RECOVERED").all():
        raise ValueError("Unexpected negative accepted provenance status")
    positive_provenance = positive_provenance.copy()
    positive_provenance["_recomputed_evidence_identity"] = (
        _validate_accepted_provenance_identities(
            positive_provenance,
            "positive",
            (SELECTED50_ID_COLUMN, "gp", "compound_chembl_id"),
            "raw_smiles",
        )
    )
    negative_provenance = negative_provenance.copy()
    negative_provenance["_recomputed_evidence_identity"] = (
        _validate_accepted_provenance_identities(
            negative_provenance,
            "negative",
            (
                SELECTED50_ID_COLUMN,
                "gp",
                "parent_compound_chembl_id",
                "zinc_id",
            ),
            "raw_decoy_smiles",
        )
    )

    out = out.copy()
    out["_manifest_index"] = out.index
    row_lookup = out.set_index(
        out[SELECTED50_ID_COLUMN].map(_normalized_identifier), drop=False
    )
    accepted_positive_ids: set[str] = set()
    for _, accepted in positives.iterrows():
        stable_id = _normalized_identifier(accepted[SELECTED50_ID_COLUMN])
        manifest_row = row_lookup.loc[stable_id]
        status = str(accepted["status"])
        provenance = positive_provenance[
            positive_provenance[SELECTED50_ID_COLUMN].map(
                _normalized_identifier
            ).eq(stable_id)
        ].copy()
        if status == "UNRESOLVED":
            if len(provenance) or _nonempty_text(accepted["canonical_smiles"]):
                raise ValueError(f"Unresolved positive has accepted evidence: {stable_id}")
            continue
        if accepted["resolution_method"] != "historical_exact_compound_id":
            raise ValueError(f"Positive accepted resolution method conflict: {stable_id}")
        generated = provenance["raw_smiles"].map(_rdkit_canonical_isomeric)
        canonical = str(accepted["canonical_smiles"]).strip()
        if (
            len(provenance) == 0
            or not generated.eq(canonical).all()
            or not provenance["canonical_smiles"].eq(canonical).all()
            or set(provenance["gp"].map(_normalized_identifier))
            != {_normalized_identifier(manifest_row["target"])}
            or set(provenance["compound_chembl_id"].map(_normalized_identifier))
            != {_normalized_identifier(manifest_row["parent_active_id"])}
        ):
            raise ValueError(f"Positive accepted provenance conflict: {stable_id}")
        validated_identities = set(provenance["_recomputed_evidence_identity"])
        multiplicity = len(validated_identities)
        agreement = int(generated.eq(canonical).sum())
        if (
            int(accepted["reference_multiplicity"]) != multiplicity
            or int(accepted["canonical_agreement_count"]) != agreement
            or agreement != multiplicity
        ):
            raise ValueError(f"Positive accepted multiplicity conflict: {stable_id}")
        idx = manifest_row["_manifest_index"]
        out.at[idx, "raw_smiles"] = canonical
        out.at[idx, "structure_source_field"] = "accepted_historical_active_smiles"
        out.at[idx, "resolution_method"] = str(accepted["resolution_method"])
        representative = provenance.sort_values(
            ["matched_path", "matched_source_row"], kind="stable"
        ).iloc[0]
        out.at[idx, "recovery_source_path"] = representative["matched_path"]
        out.at[idx, "recovery_source_row"] = representative["matched_source_row"]
        out.at[idx, "reference_multiplicity"] = multiplicity
        out.at[idx, "canonical_agreement_count"] = agreement
        out.at[idx, "recovery_provenance_json"] = provenance.drop(
            columns=["_recomputed_evidence_identity"]
        ).sort_values(
            ["matched_path", "matched_source_row"], kind="stable"
        ).to_json(orient="records")
        out.at[idx, "structure_missing_reason"] = ""
        accepted_positive_ids.add(stable_id)

    accepted_negative_ids: set[str] = set()
    for _, accepted in negatives.iterrows():
        stable_id = _normalized_identifier(accepted[SELECTED50_ID_COLUMN])
        manifest_row = row_lookup.loc[stable_id]
        provenance = negative_provenance[
            negative_provenance[SELECTED50_ID_COLUMN].map(
                _normalized_identifier
            ).eq(stable_id)
        ].copy()
        canonical = str(accepted["canonical_decoy_smiles"]).strip()
        generated = provenance["raw_decoy_smiles"].map(_rdkit_canonical_isomeric)
        expected_key = (
            _normalized_identifier(manifest_row["target"]),
            _normalized_identifier(manifest_row["parent_active_id"]),
            _normalized_identifier(manifest_row["zinc_id"]),
        )
        observed_keys = set(
            zip(
                provenance["gp"].map(_normalized_identifier),
                provenance["parent_compound_chembl_id"].map(_normalized_identifier),
                provenance["zinc_id"].map(_normalized_identifier),
            )
        )
        if (
            accepted["resolution_method"] != "historical_exact_gp_parent_zinc"
            or len(provenance) == 0
            or observed_keys != {expected_key}
            or not provenance["matched_path"].eq(
                _approved_negative_recovery_source()
            ).all()
            or not generated.eq(canonical).all()
            or not provenance["canonical_decoy_smiles"].eq(canonical).all()
        ):
            raise ValueError(f"Negative accepted provenance conflict: {stable_id}")
        validated_identities = set(provenance["_recomputed_evidence_identity"])
        multiplicity = len(validated_identities)
        agreement = int(generated.eq(canonical).sum())
        if (
            int(accepted["reference_multiplicity"]) != multiplicity
            or int(accepted["canonical_agreement_count"]) != agreement
            or agreement != multiplicity
        ):
            raise ValueError(f"Negative accepted multiplicity conflict: {stable_id}")
        idx = manifest_row["_manifest_index"]
        out.at[idx, "raw_smiles"] = canonical
        out.at[idx, "structure_source_field"] = "accepted_historical_decoy_smiles"
        out.at[idx, "resolution_method"] = str(accepted["resolution_method"])
        representative = provenance.sort_values(
            ["matched_path", "matched_source_row"], kind="stable"
        ).iloc[0]
        out.at[idx, "recovery_source_path"] = representative["matched_path"]
        out.at[idx, "recovery_source_row"] = representative["matched_source_row"]
        out.at[idx, "reference_multiplicity"] = multiplicity
        out.at[idx, "canonical_agreement_count"] = agreement
        out.at[idx, "recovery_provenance_json"] = provenance.drop(
            columns=["_recomputed_evidence_identity"]
        ).sort_values(
            ["matched_path", "matched_source_row"], kind="stable"
        ).to_json(orient="records")
        out.at[idx, "structure_missing_reason"] = ""
        accepted_negative_ids.add(stable_id)
    out = out.drop(columns=["_manifest_index"], errors="ignore")
    return out, {
        "positive_accepted": len(accepted_positive_ids),
        "positive_unresolved": int(
            positives["status"].eq("UNRESOLVED").sum()
        ),
        "negative_accepted": len(accepted_negative_ids),
        "negative_unresolved": 0,
        "conflicts": 0,
    }


def apply_selected50_structure_recovery(
    test: pd.DataFrame,
    historical_audit_dir: Path | None,
    *,
    manifest_path: Path | None = None,
    expected_reconciliation: Mapping[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resolve selected50 structures without mutating the frozen manifest."""
    out = test.copy()
    required = {
        SELECTED50_ID_COLUMN,
        "target",
        "label",
        "raw_smiles",
        "zinc_id",
        "parent_active_id",
        "original_decoy_smiles",
    }
    missing = sorted(required - set(out.columns))
    if missing:
        raise KeyError(f"Selected50 recovery lacks required columns: {missing}")
    if out[SELECTED50_ID_COLUMN].isna().any() or out[
        SELECTED50_ID_COLUMN
    ].duplicated().any():
        raise ValueError(f"{SELECTED50_ID_COLUMN} must be non-null and unique")

    def unresolved(mask: pd.Series) -> pd.Series:
        return mask & (out["raw_smiles"].isna() | out["raw_smiles"].astype("string").str.strip().eq(""))

    # Same-manifest negative recovery is zinc-only by design, but only after every
    # populated decoy structure for the zinc ID agrees canonically.
    negative = out["label"].eq(0)
    direct_neg = out.loc[
        negative
        & out["original_decoy_smiles"].notna()
        & out["original_decoy_smiles"].astype("string").str.strip().ne("")
    ].copy()
    direct_neg["_normalized_zinc"] = direct_neg["zinc_id"].map(_normalized_identifier)
    direct_neg["_canonical_decoy"] = direct_neg["original_decoy_smiles"].map(
        _rdkit_canonical_isomeric
    )
    same_manifest: dict[str, tuple[str, int, Any]] = {}
    for zinc, group in direct_neg.groupby("_normalized_zinc", sort=True):
        identities = sorted(set(group["_canonical_decoy"].dropna()))
        if zinc and len(identities) == 1:
            representative = group.sort_values(SELECTED50_ID_COLUMN, kind="stable").iloc[0]
            same_manifest[zinc] = (
                identities[0],
                len(group),
                representative[SELECTED50_ID_COLUMN],
            )
    for idx in out.index[unresolved(negative)]:
        zinc = _normalized_identifier(out.at[idx, "zinc_id"])
        recovered = same_manifest.get(zinc)
        if recovered is None:
            continue
        canonical, multiplicity, source_row = recovered
        out.at[idx, "raw_smiles"] = canonical
        out.at[idx, "structure_source_field"] = "same_manifest_decoy_smiles_by_zinc_id"
        out.at[idx, "resolution_method"] = "same_manifest_unambiguous_zinc_id"
        out.at[idx, "recovery_source_path"] = "frozen_selected50_manifest"
        out.at[idx, "recovery_source_row"] = source_row
        out.at[idx, "reference_multiplicity"] = multiplicity
        out.at[idx, "canonical_agreement_count"] = multiplicity
        out.at[idx, "structure_missing_reason"] = ""

    recovery_counts = {
        "positive_accepted": 0,
        "positive_unresolved": int(unresolved(out["label"].eq(1)).sum()),
        "negative_accepted": 0,
        "negative_unresolved": int(unresolved(negative).sum()),
        "conflicts": 0,
    }
    if historical_audit_dir is not None:
        audit_dir = Path(historical_audit_dir).expanduser().resolve()
        if manifest_path is None:
            raise ValueError("manifest_path is required for accepted recovery validation")
        out, recovery_counts = _load_and_validate_accepted_recovery(
            out, audit_dir, Path(manifest_path)
        )
        expected_recovery = {
            "positive_accepted": 7,
            "positive_unresolved": 9,
            "negative_accepted": 202,
            "negative_unresolved": 0,
            "conflicts": 0,
        }
        if recovery_counts != expected_recovery:
            raise ValueError(
                "Historical recovery reconciliation mismatch: "
                f"observed={recovery_counts}, expected={expected_recovery}"
            )

    out.loc[unresolved(out["label"].eq(1)), "resolution_method"] = "unresolved"
    out.loc[unresolved(negative), "resolution_method"] = "unresolved"
    out.loc[
        unresolved(out["label"].eq(1)), "structure_missing_reason"
    ] = "missing_active_structure_after_recovery"
    out.loc[
        unresolved(negative), "structure_missing_reason"
    ] = "missing_decoy_structure_after_recovery"

    eligible_positive = int(
        (out["label"].eq(1) & ~unresolved(out["label"].eq(1))).sum()
    )
    eligible_negative = int((negative & ~unresolved(negative)).sum())
    reconciliation = {
        **recovery_counts,
        "positive_eligible": eligible_positive,
        "positive_unresolved_total": int(unresolved(out["label"].eq(1)).sum()),
        "negative_eligible": eligible_negative,
        "negative_unresolved_total": int(unresolved(negative).sum()),
        "total_eligible": eligible_positive + eligible_negative,
        "total_unresolved": int(unresolved(pd.Series(True, index=out.index)).sum()),
        "total_rows": len(out),
    }
    if expected_reconciliation is not None:
        observed = {
            key: int(reconciliation.get(key, -1))
            for key in expected_reconciliation
        }
        expected = {key: int(value) for key, value in expected_reconciliation.items()}
        if observed != expected:
            raise ValueError(
                "Selected50 chemistry count reconciliation mismatch: "
                f"observed={observed}, expected={expected}"
            )
    out = out.drop(columns=["_manifest_index"], errors="ignore")
    return out, reconciliation


def canonicalize_unique(raw_values: Sequence[str], n_jobs: int, log: Log) -> pd.DataFrame:
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError("RDKit is required") from exc

    unique = pd.Series(raw_values, dtype="string").dropna().str.strip()
    unique = unique[unique != ""].drop_duplicates().tolist()
    log(f"Canonicalizing {len(unique):,} unique SMILES with RDKit {getattr(rdBase, 'rdkitVersion', 'unknown')}")

    def work(chunk: list[str]) -> list[tuple[str, str | None, str | None, int]]:
        out: list[tuple[str, str | None, str | None, int]] = []
        for raw in chunk:
            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                out.append((raw, None, None, 0))
                continue
            can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
            scaffold = Chem.MolToSmiles(scaffold_mol, canonical=True, isomericSmiles=True)
            if not scaffold:
                scaffold = None
            out.append((raw, can, scaffold, 1))
        return out

    jobs = max(1, int(n_jobs))
    if jobs == 1 or len(unique) < 20_000:
        rows = work(unique)
    else:
        try:
            from joblib import Parallel, delayed
            n_chunks = min(len(unique), jobs * 8)
            chunks = [x.tolist() for x in np.array_split(np.asarray(unique, dtype=object), n_chunks) if len(x)]
            parts = Parallel(n_jobs=jobs, prefer="processes", verbose=0)(delayed(work)(chunk) for chunk in chunks)
            rows = [row for part in parts for row in part]
        except Exception as exc:
            log(f"Parallel canonicalization failed ({exc}); falling back to one process")
            rows = work(unique)
    return pd.DataFrame(rows, columns=["raw_smiles", "canonical_smiles", "murcko_scaffold", "valid"])


def attach_chem_cache(df: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(cache, on="raw_smiles", how="left", validate="many_to_one")
    out["valid"] = out["valid"].fillna(0).astype(np.int8)
    return out


def selected50_chemistry_tables(
    test: pd.DataFrame,
    expected_gps: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build row-level chemistry audit, missing rows, and strict GP availability."""
    required = {
        SELECTED50_ID_COLUMN,
        "target",
        "label",
        "chemistry_class",
        "structure_source_field",
        "structure_missing_reason",
        "stable_compound_id",
        "canonical_smiles",
        "valid",
    }
    missing_cols = sorted(required - set(test.columns))
    if missing_cols:
        raise KeyError(f"Selected50 chemistry table lacks required columns: {missing_cols}")
    if test[SELECTED50_ID_COLUMN].isna().any():
        raise ValueError(f"{SELECTED50_ID_COLUMN} contains null values")
    if test[SELECTED50_ID_COLUMN].duplicated().any():
        raise ValueError(f"{SELECTED50_ID_COLUMN} contains duplicate values")

    audit = test.copy()
    audit["canonical_modeled_smiles"] = audit["canonical_smiles"]
    audit["structure_valid"] = (
        audit["valid"].eq(1) & audit["canonical_modeled_smiles"].notna()
    )
    empty_reason = audit["structure_missing_reason"].fillna("").eq("")
    audit.loc[
        ~audit["structure_valid"] & empty_reason,
        "structure_missing_reason",
    ] = "rdkit_parse_failed"

    neg = audit[audit["label"].eq(0)]
    valid_neg = neg[neg["structure_valid"]].copy()
    pair_cols = ["target", "canonical_modeled_smiles"]
    row_mult = valid_neg.groupby(pair_cols, dropna=False).size().rename(
        "selected_row_multiplicity"
    )
    parent_mult = valid_neg.groupby(pair_cols, dropna=False)["parent_active_id"].nunique(
        dropna=True
    ).rename("distinct_parent_count")
    path_col = "ligand_clean_path" if "ligand_clean_path" in valid_neg else None
    if path_col:
        path_mult = valid_neg.groupby(pair_cols, dropna=False)[path_col].nunique(
            dropna=True
        ).rename("distinct_path_count")
    else:
        path_mult = row_mult.rename("distinct_path_count") * 0
    cross_target = valid_neg.groupby("canonical_modeled_smiles", dropna=False)[
        "target"
    ].nunique().rename("cross_target_count")
    for series in (row_mult, parent_mult, path_mult):
        audit = audit.merge(series, on=pair_cols, how="left", validate="many_to_one")
    audit = audit.merge(
        cross_target,
        on="canonical_modeled_smiles",
        how="left",
        validate="many_to_one",
    )
    multiplicity_cols = (
        "selected_row_multiplicity",
        "distinct_parent_count",
        "distinct_path_count",
        "cross_target_count",
    )
    for col in multiplicity_cols:
        audit[col] = pd.to_numeric(audit[col], errors="coerce").astype("Int64")

    missing_keep = [
        SELECTED50_ID_COLUMN,
        "target",
        "zinc_id",
        "parent_active_id",
        "source",
        "selected50_resolution_method",
        "ligand_clean_path",
        "dock_raw_path",
        "structure_missing_reason",
        "resolution_method",
        "recovery_source_path",
        "recovery_source_row",
        "reference_multiplicity",
        "canonical_agreement_count",
    ]
    missing_keep = [col for col in missing_keep if col in audit]
    missing_structures = audit.loc[~audit["structure_valid"], missing_keep].copy()
    missing_structures = missing_structures.rename(
        columns={
            "target": "gp",
            "parent_active_id": "parent_compound_chembl_id",
            "structure_missing_reason": "exclusion_reason",
        }
    )

    observed_gps = sorted(audit["target"].dropna().astype(str).unique())
    expected = sorted(map(str, expected_gps)) if expected_gps is not None else observed_gps
    if len(expected) != len(set(expected)):
        raise ValueError("Expected GP list contains duplicates")
    extra = sorted(set(observed_gps) - set(expected))
    missing_gp_rows = sorted(set(expected) - set(observed_gps))
    if extra or missing_gp_rows:
        raise ValueError(
            f"Selected50 GP set mismatch: missing={missing_gp_rows}, extra={extra}"
        )
    rows = []
    for gp in expected:
        g = audit[audit["target"].astype(str).eq(gp)]
        pos = g[g["label"].eq(1)]
        dec = g[g["label"].eq(0)]
        valid_pos = pos[pos["structure_valid"]]
        valid_dec = dec[dec["structure_valid"]]
        pos_status = "PASS" if len(pos) and len(valid_pos) == len(pos) else (
            "NOT_ESTIMABLE" if len(valid_pos) == 0 else "PARTIAL"
        )
        neg_status = "PASS" if len(dec) and len(valid_dec) == len(dec) else (
            "NOT_ESTIMABLE" if len(valid_dec) == 0 else "PARTIAL"
        )
        reasons = sorted(
            set(
                g.loc[
                    ~g["structure_valid"], "structure_missing_reason"
                ].dropna().astype(str)
            )
            - {""}
        )
        rows.append(
            {
                "gp": gp,
                "n_positive_rows": len(pos),
                "n_valid_positive_structures": len(valid_pos),
                "n_unique_positive_compounds": valid_pos[
                    "canonical_modeled_smiles"
                ].nunique(),
                "n_negative_rows": len(dec),
                "n_valid_negative_structures": len(valid_dec),
                "n_unique_negative_compounds": valid_dec[
                    "canonical_modeled_smiles"
                ].nunique(),
                "positive_status": pos_status,
                "negative_status": neg_status,
                "missing_reason": ";".join(reasons),
            }
        )
    availability = pd.DataFrame(rows)
    if len(availability) != len(expected) or availability["gp"].duplicated().any():
        raise RuntimeError("GP availability table is not exactly one row per expected GP")
    return audit, missing_structures, availability


def stratified_cap(df: pd.DataFrame, cap: int, seed: int, group_cols: Sequence[str] = ("target",)) -> pd.DataFrame:
    if cap <= 0 or len(df) <= cap:
        return df.copy()
    rng = np.random.default_rng(seed)
    cols = [c for c in group_cols if c in df.columns]
    if not cols:
        idx = rng.choice(len(df), size=cap, replace=False)
        return df.iloc[np.sort(idx)].copy()
    groups = list(df.groupby(cols, dropna=False, sort=True))
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    raw = sizes / sizes.sum() * cap
    alloc = np.maximum(1, np.floor(raw).astype(int))
    while alloc.sum() > cap:
        candidates = np.where(alloc > 1)[0]
        if len(candidates) == 0:
            break
        i = candidates[np.argmax(alloc[candidates] - raw[candidates])]
        alloc[i] -= 1
    while alloc.sum() < cap:
        room = np.where(alloc < sizes)[0]
        if len(room) == 0:
            break
        i = room[np.argmax(raw[room] - alloc[room])]
        alloc[i] += 1
    parts = []
    for (key, g), n_take in zip(groups, alloc):
        n_take = int(min(n_take, len(g)))
        local_seed = int(rng.integers(0, 2**31 - 1))
        parts.append(g.sample(n=n_take, random_state=local_seed, replace=False))
    result = pd.concat(parts, ignore_index=True)
    if len(result) > cap:
        result = result.sample(n=cap, random_state=seed)
    return result.reset_index(drop=True)


def compare_prefix_1d(a: np.memmap, b: np.memmap, n: int, chunk: int = 5_000_000) -> tuple[int, int | None]:
    mismatches = 0
    first: int | None = None
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        neq = np.asarray(a[start:stop]) != np.asarray(b[start:stop])
        count = int(np.count_nonzero(neq))
        if count and first is None:
            first = start + int(np.flatnonzero(neq)[0])
        mismatches += count
    return mismatches, first


def compare_x_sample(
    ds_a: DatasetPaths,
    meta_a: Mapping[str, Any],
    ds_b: DatasetPaths,
    meta_b: Mapping[str, Any],
    prefix_n: int,
    n_sample: int,
    seed: int,
    log: Log,
) -> dict[str, Any]:
    shape_a = tuple(map(int, meta_a["sample_shape"]))
    shape_b = tuple(map(int, meta_b["sample_shape"]))
    if shape_a != shape_b:
        return {"status": "FAIL", "reason": f"shape mismatch {shape_a} vs {shape_b}"}
    da = dtype_from_name(ds_a.x_path, meta_a, "x_dtype")
    db = dtype_from_name(ds_b.x_path, meta_b, "x_dtype")
    xa = memmap_x(ds_a.x_path, da, int(meta_a["n_samples"]), shape_a)
    xb = memmap_x(ds_b.x_path, db, int(meta_b["n_samples"]), shape_b)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(prefix_n, size=min(n_sample, prefix_n), replace=False))
    exact = 0
    close = 0
    max_abs = 0.0
    checksum_rows = []
    for idx in indices:
        va = np.asarray(xa[int(idx)], dtype=np.float32)
        vb = np.asarray(xb[int(idx)], dtype=np.float32)
        eq = np.array_equal(va, vb)
        cl = np.allclose(va, vb, rtol=0.0, atol=0.0)
        exact += int(eq)
        close += int(cl)
        if va.size:
            max_abs = max(max_abs, float(np.max(np.abs(va - vb))))
        if len(checksum_rows) < 50:
            checksum_rows.append({
                "row_position": int(idx),
                f"{ds_a.name}_sha256": hashlib.sha256(va.tobytes()).hexdigest(),
                f"{ds_b.name}_sha256": hashlib.sha256(vb.tobytes()).hexdigest(),
                "equal": bool(eq),
            })
    del xa, xb
    log(f"Voxel sample parity {ds_a.name} vs {ds_b.name}: exact {exact}/{len(indices)}, max abs {max_abs}")
    return {
        "status": "PASS" if exact == len(indices) else "FAIL",
        "n_sample": int(len(indices)),
        "n_exact_equal": exact,
        "n_allclose_zero_tol": close,
        "max_abs_difference": max_abs,
        "dtype_a": str(da),
        "dtype_b": str(db),
        "sample_checksums": checksum_rows,
    }


def dataset_preflight(ds: DatasetPaths, meta: Mapping[str, Any]) -> dict[str, Any]:
    n = int(meta["n_samples"])
    shape = tuple(map(int, meta["sample_shape"]))
    xdtype = dtype_from_name(ds.x_path, meta, "x_dtype")
    ydtype = dtype_from_name(ds.y_path, meta, "y_dtype")
    expected_x = expected_bytes(n, shape, xdtype)
    expected_y = expected_bytes(n, (), ydtype)
    result = {
        "dataset": ds.name,
        "root": str(ds.root),
        "n_samples": n,
        "sample_shape": list(shape),
        "x_dtype": str(xdtype),
        "y_dtype": str(ydtype),
        "x_path": str(ds.x_path),
        "x_bytes_expected": expected_x,
        "x_bytes_actual": ds.x_path.stat().st_size,
        "x_size_ok": ds.x_path.stat().st_size == expected_x,
        "y_bytes_expected": expected_y,
        "y_bytes_actual": ds.y_path.stat().st_size,
        "y_size_ok": ds.y_path.stat().st_size == expected_y,
        "row_meta_rows": count_table_rows(ds.row_meta),
    }
    result["row_meta_ok"] = result["row_meta_rows"] == n
    if ds.fold_path:
        fdtype = dtype_from_name(ds.fold_path, meta, "fold_dtype")
        expected_f = expected_bytes(n, (), fdtype)
        result.update({
            "fold_dtype": str(fdtype),
            "fold_bytes_expected": expected_f,
            "fold_bytes_actual": ds.fold_path.stat().st_size,
            "fold_size_ok": ds.fold_path.stat().st_size == expected_f,
        })
    return result


def prefix_audit(
    datasets: Mapping[str, DatasetPaths],
    metas: Mapping[str, Mapping[str, Any]],
    outdir: Path,
    voxel_sample: int,
    seed: int,
    log: Log,
) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    pairs = (("old", "active"), ("old", "both"), ("active", "both"))
    rows = []
    details: dict[str, Any] = {}
    for i, (a_name, b_name) in enumerate(pairs):
        a, b = datasets[a_name], datasets[b_name]
        ma, mb = metas[a_name], metas[b_name]
        n = int(ma["n_samples"])
        if int(mb["n_samples"]) < n:
            rows.append({"pair": f"{a_name}_vs_{b_name}", "status": "FAIL", "reason": "second set shorter"})
            continue
        ya = memmap_1d(a.y_path, dtype_from_name(a.y_path, ma, "y_dtype"), int(ma["n_samples"]))
        yb = memmap_1d(b.y_path, dtype_from_name(b.y_path, mb, "y_dtype"), int(mb["n_samples"]))
        ymis, yfirst = compare_prefix_1d(ya, yb, n)
        del ya, yb
        fmis: int | None = None
        ffirst: int | None = None
        if a.fold_path and b.fold_path:
            fa = memmap_1d(a.fold_path, dtype_from_name(a.fold_path, ma, "fold_dtype"), int(ma["n_samples"]))
            fb = memmap_1d(b.fold_path, dtype_from_name(b.fold_path, mb, "fold_dtype"), int(mb["n_samples"]))
            fmis, ffirst = compare_prefix_1d(fa, fb, n)
            del fa, fb
        voxel = compare_x_sample(a, ma, b, mb, n, voxel_sample, seed + i * 101, log)
        status = "PASS" if ymis == 0 and (fmis in (None, 0)) and voxel["status"] == "PASS" else "FAIL"
        row = {
            "pair": f"{a_name}_vs_{b_name}",
            "prefix_n": n,
            "label_mismatches": ymis,
            "first_label_mismatch": yfirst,
            "fold_mismatches": fmis,
            "first_fold_mismatch": ffirst,
            "voxel_sample_status": voxel["status"],
            "voxel_sample_n": voxel.get("n_sample"),
            "voxel_exact_equal": voxel.get("n_exact_equal"),
            "voxel_max_abs_difference": voxel.get("max_abs_difference"),
            "status": status,
        }
        rows.append(row)
        details[row["pair"]] = voxel
    frame = pd.DataFrame(rows)
    frame.to_csv(outdir / "prefix_parity_summary.tsv", sep="\t", index=False)
    json_dump(details, outdir / "voxel_sample_details.json")
    return frame


def internal_fold_audit(name: str, df: pd.DataFrame, heldout_fold: int) -> dict[str, Any]:
    valid = df[(df["valid"] == 1) & df["canonical_smiles"].notna()].copy()
    train = valid[valid["fold"] != heldout_fold]
    val = valid[valid["fold"] == heldout_fold]
    train_mol = set(train["canonical_smiles"])
    val_mol = set(val["canonical_smiles"])
    train_pair = set(zip(train["target"], train["canonical_smiles"]))
    val_pair = set(zip(val["target"], val["canonical_smiles"]))
    train_scaf = set(train["murcko_scaffold"])
    val_scaf = set(val["murcko_scaffold"])
    train_target = set(train["target"])
    val_target = set(val["target"])
    return {
        "dataset": name,
        "heldout_fold": heldout_fold,
        "n_train_rows": len(train),
        "n_val_rows": len(val),
        "n_train_unique_molecules": len(train_mol),
        "n_val_unique_molecules": len(val_mol),
        "exact_molecule_intersection": len(train_mol & val_mol),
        "val_molecule_overlap_fraction": len(train_mol & val_mol) / len(val_mol) if val_mol else math.nan,
        "target_molecule_intersection": len(train_pair & val_pair),
        "val_target_molecule_overlap_fraction": len(train_pair & val_pair) / len(val_pair) if val_pair else math.nan,
        "murcko_scaffold_intersection": len(train_scaf & val_scaf),
        "val_scaffold_overlap_fraction": len(train_scaf & val_scaf) / len(val_scaf) if val_scaf else math.nan,
        "target_intersection": len(train_target & val_target),
        "val_target_overlap_fraction": len(train_target & val_target) / len(val_target) if val_target else math.nan,
        "train_positive_fraction": float(train["label"].mean()) if len(train) else math.nan,
        "val_positive_fraction": float(val["label"].mean()) if len(val) else math.nan,
    }


def exact_train_test_overlap(name: str, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    tr = train[(train["valid"] == 1) & train["canonical_smiles"].notna()]
    te = test[(test["valid"] == 1) & test["canonical_smiles"].notna()]
    tr_mol = set(tr["canonical_smiles"])
    te_mol = set(te["canonical_smiles"])
    tr_pair = set(zip(tr["target"], tr["canonical_smiles"]))
    te_pair = set(zip(te["target"], te["canonical_smiles"]))
    return {
        "dataset": name,
        "compound_only_intersection": len(tr_mol & te_mol),
        "test_compound_overlap_fraction": len(tr_mol & te_mol) / len(te_mol) if te_mol else math.nan,
        "target_compound_intersection": len(tr_pair & te_pair),
        "test_target_compound_overlap_fraction": len(tr_pair & te_pair) / len(te_pair) if te_pair else math.nan,
    }


def build_groups(old: pd.DataFrame, active: pd.DataFrame, both: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    n_old = len(old)
    n_active = len(active)
    groups = {
        "old_active": old[old["label"] == 1],
        "old_negative": old[old["label"] == 0],
        "new_active": active.iloc[n_old:][active.iloc[n_old:]["label"] == 1],
        "new_inactive": both.iloc[n_active:][both.iloc[n_active:]["label"] == 0],
        "test_active": test[test["label"] == 1],
        "test_decoy": test[test["label"] == 0],
    }
    clean: dict[str, pd.DataFrame] = {}
    for name, df in groups.items():
        x = df[(df["valid"] == 1) & df["canonical_smiles"].notna()].copy()
        x = x.drop_duplicates(["target", "canonical_smiles"]).reset_index(drop=True)
        x["chem_group"] = name
        clean[name] = x
    return clean


def fp_matrix(smiles: Sequence[str]) -> tuple[sparse.csr_matrix, list[Any], list[str]]:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as exc:
        raise RuntimeError("RDKit is required") from exc
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    rows: list[int] = []
    cols: list[int] = []
    fps: list[Any] = []
    valid_smiles: list[str] = []
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(text))
        if mol is None:
            continue
        fp = gen.GetFingerprint(mol)
        on = list(fp.GetOnBits())
        out_i = len(fps)
        rows.extend([out_i] * len(on))
        cols.extend(on)
        fps.append(fp)
        valid_smiles.append(str(text))
    data = np.ones(len(rows), dtype=np.uint8)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(len(fps), 2048), dtype=np.uint8)
    return mat, fps, valid_smiles


def align_valid_smiles_occurrences(
    frame: pd.DataFrame,
    valid_smiles: Sequence[str],
    smiles_col: str = "canonical_smiles",
) -> pd.DataFrame:
    """Align fingerprint rows to metadata by occurrence, preserving duplicates."""
    positions_by_smiles: dict[str, deque[int]] = defaultdict(deque)
    for row_pos, value in enumerate(frame[smiles_col].astype(str).tolist()):
        positions_by_smiles[value].append(row_pos)

    positions: list[int] = []
    for value in valid_smiles:
        key = str(value)
        queue = positions_by_smiles.get(key)
        if not queue:
            raise RuntimeError(
                "Could not align a valid SMILES occurrence back to metadata: "
                f"{key!r}"
            )
        positions.append(queue.popleft())

    aligned = frame.iloc[positions].reset_index(drop=True)
    if len(aligned) != len(valid_smiles):
        raise RuntimeError(
            "Fingerprint/metadata length mismatch after occurrence alignment: "
            f"metadata={len(aligned)}, fingerprints={len(valid_smiles)}"
        )
    return aligned


def approximate_nn(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    n_neighbors: int,
    seed: int,
    n_jobs: int,
    log: Log,
    exclude_exact_canonical_match: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from rdkit import DataStructs

    ref = ref_df.drop_duplicates("canonical_smiles").reset_index(drop=True)
    query = query_df.drop_duplicates(["target", "canonical_smiles"]).reset_index(drop=True)
    ref_mat, ref_fps, ref_smiles = fp_matrix(ref["canonical_smiles"].astype(str).tolist())
    query_mat, query_fps, query_smiles = fp_matrix(query["canonical_smiles"].astype(str).tolist())
    if len(ref_fps) == 0 or len(query_fps) == 0:
        return pd.DataFrame(), {"status": "EMPTY"}
    ref = align_valid_smiles_occurrences(ref, ref_smiles)
    query = align_valid_smiles_occurrences(query, query_smiles)
    if len(ref) != len(ref_fps) or len(query) != len(query_fps):
        raise RuntimeError(
            "Nearest-neighbour fingerprint/metadata alignment failed: "
            f"ref={len(ref)}/{len(ref_fps)}, query={len(query)}/{len(query_fps)}"
        )
    k = min(max(1, n_neighbors), len(ref_fps))
    method = "pynndescent_jaccard_exact_rerank"
    candidates: np.ndarray
    try:
        from pynndescent import NNDescent
        log(f"Building PyNNDescent index: ref={len(ref_fps):,}, query={len(query_fps):,}, k={k}")
        index = NNDescent(
            ref_mat,
            metric="jaccard",
            n_neighbors=min(max(20, k * 4), max(2, len(ref_fps) - 1)),
            random_state=seed,
            n_jobs=n_jobs,
            low_memory=True,
            compressed=False,
        )
        candidates, _ = index.query(query_mat, k=min(max(k * 8, 64), len(ref_fps)))
    except Exception as exc:
        method = "deterministic_inverted_bit_candidates_exact_rerank"
        log(f"PyNNDescent unavailable/failed ({exc}); using deterministic inverted-bit fallback")
        bit_to_refs: dict[int, list[int]] = defaultdict(list)
        for j, fp in enumerate(ref_fps):
            for bit in fp.GetOnBits():
                bit_to_refs[int(bit)].append(j)
        rng = np.random.default_rng(seed)
        rows = []
        for qfp in query_fps:
            qbits = list(qfp.GetOnBits())
            qbits.sort(key=lambda bit: len(bit_to_refs.get(int(bit), ())))
            cand: set[int] = set()
            for bit in qbits[:12]:
                vals = bit_to_refs.get(int(bit), ())
                if len(vals) > 20_000:
                    vals = rng.choice(np.asarray(vals), size=20_000, replace=False).tolist()
                cand.update(vals)
                if len(cand) >= 20_000:
                    break
            if not cand:
                cand = set(rng.choice(len(ref_fps), size=min(10_000, len(ref_fps)), replace=False).tolist())
            arr = np.fromiter(cand, dtype=np.int64)
            if len(arr) > 20_000:
                arr = rng.choice(arr, size=20_000, replace=False)
            rows.append(arr)
        maxlen = max(len(x) for x in rows)
        candidates = np.full((len(rows), maxlen), -1, dtype=np.int64)
        for i, arr in enumerate(rows):
            candidates[i, : len(arr)] = arr

    out_rows: list[dict[str, Any]] = []
    for i, qfp in enumerate(query_fps):
        cand = candidates[i]
        cand = cand[cand >= 0]
        cand = np.unique(cand)
        if exclude_exact_canonical_match:
            query_smiles = str(query.iloc[i]["canonical_smiles"])
            cand = np.asarray(
                [
                    int(j)
                    for j in cand
                    if str(ref.iloc[int(j)]["canonical_smiles"]) != query_smiles
                ],
                dtype=np.int64,
            )
        if len(cand) == 0:
            raise RuntimeError(
                "No nearest-neighbour candidates remain after exact canonical-SMILES exclusion"
            )
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, [ref_fps[int(j)] for j in cand]), dtype=float)
        order = np.argsort(-sims)[:k]
        best_idx = cand[order]
        best_sims = sims[order]
        base = query.iloc[i]
        row: dict[str, Any] = {
            "query_target": str(base["target"]),
            "query_smiles": str(base["canonical_smiles"]),
            "nn_similarity_1": float(best_sims[0]),
            "nn_ref_smiles_1": str(ref.iloc[int(best_idx[0])]["canonical_smiles"]),
            "nn_ref_target_1": str(ref.iloc[int(best_idx[0])]["target"]),
            "same_target_nn": bool(str(base["target"]) == str(ref.iloc[int(best_idx[0])]["target"])),
            "candidate_count": int(len(cand)),
            "coverage_family": (
                "novelty_sensitive_exact_match_excluded"
                if exclude_exact_canonical_match
                else "raw_including_cross_target_exact_reuse"
            ),
        }
        for rank, sim in enumerate(best_sims[: min(5, len(best_sims))], start=1):
            row[f"nn_similarity_{rank}"] = float(sim)
            row[f"nn_ref_index_{rank}"] = int(best_idx[rank - 1])
        out_rows.append(row)
    return pd.DataFrame(out_rows), {
        "status": "PASS",
        "method": method,
        "n_reference_unique": len(ref_fps),
        "n_query_unique": len(query_fps),
        "k": k,
        "fingerprint": "Morgan radius=2 fpSize=2048 includeChirality=True",
        "exclude_exact_canonical_match": bool(exclude_exact_canonical_match),
    }


def summarize_nn(per_molecule: pd.DataFrame, comparison: str) -> pd.DataFrame:
    if per_molecule.empty:
        return pd.DataFrame()
    rows = []
    for gp, g in per_molecule.groupby("query_target", sort=True):
        x = g["nn_similarity_1"].to_numpy(float)
        rows.append({
            "comparison": comparison,
            "coverage_family": str(g["coverage_family"].iloc[0]),
            "gp": gp,
            "n_query": len(x),
            "nn_mean": float(np.mean(x)),
            "nn_median": float(np.median(x)),
            "nn_p10": float(np.quantile(x, 0.10)),
            "nn_p25": float(np.quantile(x, 0.25)),
            "fraction_ge_0.3": float(np.mean(x >= 0.3)),
            "fraction_ge_0.5": float(np.mean(x >= 0.5)),
            "fraction_ge_0.7": float(np.mean(x >= 0.7)),
            "same_target_nn_fraction": float(g["same_target_nn"].mean()),
        })
    return pd.DataFrame(rows)


def scaffold_coverage(
    query: pd.DataFrame,
    ref: pd.DataFrame,
    comparison: str,
    exclude_exact_canonical_match: bool = False,
) -> pd.DataFrame:
    ref_pairs = ref[["canonical_smiles", "murcko_scaffold"]].dropna(
        subset=["canonical_smiles", "murcko_scaffold"]
    ).drop_duplicates()
    scaffold_to_smiles = ref_pairs.groupby("murcko_scaffold")[
        "canonical_smiles"
    ].agg(lambda x: set(map(str, x)))
    rows = []
    for gp, g in query.groupby("target", sort=True):
        cyclic = g[g["murcko_scaffold"].notna()].copy()
        scaf = cyclic["murcko_scaffold"].astype(str)
        unique = set(scaf)
        def covered(row: pd.Series) -> bool:
            candidates = scaffold_to_smiles.get(row["murcko_scaffold"], set())
            if exclude_exact_canonical_match:
                return any(smi != str(row["canonical_smiles"]) for smi in candidates)
            return bool(candidates)
        row_overlap = cyclic.apply(covered, axis=1) if len(cyclic) else pd.Series(dtype=bool)
        unique_covered = set(
            cyclic.loc[row_overlap.to_numpy(bool), "murcko_scaffold"].astype(str)
        ) if len(cyclic) else set()
        n_acyclic = int(g["murcko_scaffold"].isna().sum())
        rows.append({
            "comparison": comparison,
            "coverage_family": (
                "novelty_sensitive_exact_match_excluded"
                if exclude_exact_canonical_match
                else "raw_including_cross_target_exact_reuse"
            ),
            "gp": gp,
            "n_query_rows": len(g),
            "n_query_cyclic_rows": len(cyclic),
            "n_query_acyclic_rows": n_acyclic,
            "query_acyclic_fraction": n_acyclic / len(g) if len(g) else math.nan,
            "n_query_unique_scaffolds": len(unique),
            "row_scaffold_overlap_fraction": float(row_overlap.mean()) if len(cyclic) else math.nan,
            "unique_scaffold_overlap_fraction": len(unique_covered) / len(unique) if unique else math.nan,
            "scaffold_denominator_policy": "acyclic molecules excluded",
        })
    return pd.DataFrame(rows)


def butina_candidate_overlap(
    query: pd.DataFrame,
    ref: pd.DataFrame,
    nn: pd.DataFrame,
    comparison: str,
    seed: int,
    max_query_per_gp: int = 200,
    sim_threshold: float = 0.6,
) -> pd.DataFrame:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.ML.Cluster import Butina
    except ImportError:
        return pd.DataFrame()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    qmap = query.drop_duplicates(["target", "canonical_smiles"]).set_index(["target", "canonical_smiles"])
    ref_unique = ref.drop_duplicates("canonical_smiles").reset_index(drop=True)
    rows = []
    for gp, ng in nn.groupby("query_target", sort=True):
        ng = ng.sample(n=min(len(ng), max_query_per_gp), random_state=seed)
        q_smiles = ng["query_smiles"].astype(str).tolist()
        ref_ids: set[int] = set()
        for col in [c for c in ng.columns if c.startswith("nn_ref_index_")]:
            ref_ids.update(pd.to_numeric(ng[col], errors="coerce").dropna().astype(int).tolist())
        r_smiles = ref_unique.iloc[sorted(i for i in ref_ids if 0 <= i < len(ref_unique))]["canonical_smiles"].astype(str).tolist()
        all_smiles = q_smiles + r_smiles
        labels = ["query"] * len(q_smiles) + ["reference"] * len(r_smiles)
        fps = []
        kept_labels = []
        for smi, lab in zip(all_smiles, labels):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fps.append(gen.GetFingerprint(mol))
                kept_labels.append(lab)
        n = len(fps)
        if n < 2:
            continue
        dists: list[float] = []
        for i in range(1, n):
            dists.extend(1.0 - x for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
        clusters = Butina.ClusterData(dists, n, 1.0 - sim_threshold, isDistData=True, reordering=True)
        mixed_query = 0
        query_total = sum(lab == "query" for lab in kept_labels)
        n_mixed_clusters = 0
        for cluster in clusters:
            labs = [kept_labels[i] for i in cluster]
            if "query" in labs and "reference" in labs:
                n_mixed_clusters += 1
                mixed_query += sum(lab == "query" for lab in labs)
        rows.append({
            "comparison": comparison,
            "gp": gp,
            "method": "candidate-restricted Butina; query plus top-5 NN candidates",
            "similarity_threshold": sim_threshold,
            "n_query_clustered": query_total,
            "n_reference_candidates": sum(lab == "reference" for lab in kept_labels),
            "n_clusters": len(clusters),
            "n_mixed_clusters": n_mixed_clusters,
            "query_in_mixed_cluster_fraction": mixed_query / query_total if query_total else math.nan,
        })
    return pd.DataFrame(rows)


def rdkit_descriptors(smiles: Sequence[str]) -> pd.DataFrame:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        rows.append({
            "canonical_smiles": str(smi),
            "mw": float(Descriptors.MolWt(mol)),
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "hbd": float(Lipinski.NumHDonors(mol)),
            "hba": float(Lipinski.NumHAcceptors(mol)),
            "rotatable": float(Lipinski.NumRotatableBonds(mol)),
            "rings": float(rdMolDescriptors.CalcNumRings(mol)),
            "heavy_atoms": float(mol.GetNumHeavyAtoms()),
            "formal_charge": float(sum(a.GetFormalCharge() for a in mol.GetAtoms())),
            "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        })
    return pd.DataFrame(rows)


def domain_classifier(left: pd.DataFrame, right: pd.DataFrame, left_name: str, right_name: str, cap: int, seed: int) -> dict[str, Any]:
    l = left.drop_duplicates("canonical_smiles")
    r = right.drop_duplicates("canonical_smiles")
    n = min(len(l), len(r), cap)
    if n < 100:
        return {"left": left_name, "right": right_name, "status": "INSUFFICIENT", "n_per_class": n}
    l = l.sample(n=n, random_state=seed)
    r = r.sample(n=n, random_state=seed + 1)
    ld = rdkit_descriptors(l["canonical_smiles"].astype(str).tolist())
    rd = rdkit_descriptors(r["canonical_smiles"].astype(str).tolist())
    n = min(len(ld), len(rd))
    ld, rd = ld.iloc[:n], rd.iloc[:n]
    features = [c for c in ld.columns if c != "canonical_smiles"]
    X = pd.concat([ld[features], rd[features]], ignore_index=True).to_numpy(float)
    y = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    pred = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    auc = float(roc_auc_score(y, pred))
    return {
        "left": left_name,
        "right": right_name,
        "status": "PASS",
        "n_per_class": n,
        "descriptor_classifier_auc": auc,
        "interpretation": "0.5 = difficult to distinguish; closer to 1 = stronger descriptor-domain shift",
    }


def run_umap(groups: Mapping[str, pd.DataFrame], outdir: Path, total_cap: int, seed: int, n_jobs: int, log: Log) -> dict[str, Any]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap
    except Exception as exc:
        return {"status": "SKIPPED", "reason": f"umap-learn/matplotlib unavailable: {exc}"}
    names = list(groups)
    per = max(100, total_cap // max(1, len(names)))
    sampled = []
    sampling = []
    for i, name in enumerate(names):
        x = groups[name].drop_duplicates("canonical_smiles")
        x = stratified_cap(x, min(per, len(x)), seed + i * 17)
        sampled.append(x.assign(chem_group=name))
        sampling.append({"group": name, "available": len(groups[name].drop_duplicates("canonical_smiles")), "sampled": len(x)})
    frame = pd.concat(sampled, ignore_index=True)
    mat, _, valid = fp_matrix(frame["canonical_smiles"].astype(str).tolist())
    frame = align_valid_smiles_occurrences(frame, valid)
    if mat.shape[0] != len(frame):
        raise RuntimeError(
            "UMAP fingerprint/metadata alignment failed: "
            f"matrix_rows={mat.shape[0]}, metadata_rows={len(frame)}"
        )
    log(f"Running UMAP on {len(frame):,} sampled molecule-group occurrences")
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.15,
        n_components=2,
        metric="jaccard",
        random_state=seed,
        n_jobs=1 if seed is not None else n_jobs,
        low_memory=True,
    )
    emb = reducer.fit_transform(mat)
    frame["umap1"] = emb[:, 0]
    frame["umap2"] = emb[:, 1]
    frame.to_csv(outdir / "umap_coordinates.tsv.gz", sep="\t", index=False, compression="gzip")
    plt.figure(figsize=(10, 8))
    for name, g in frame.groupby("chem_group", sort=False):
        plt.scatter(g["umap1"], g["umap2"], s=7, alpha=0.55, label=name)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.title("Morgan fingerprint UMAP (diagnostic capped sample)")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "morgan_umap.png", dpi=220)
    plt.close()
    return {
        "status": "PASS",
        "n_total": len(frame),
        "sampling": sampling,
        "fingerprint": "Morgan radius=2 fpSize=2048 includeChirality=True",
        "warning": "UMAP is qualitative and stochastic; use nearest-neighbour and scaffold metrics for quantitative conclusions.",
    }


def strict_prediction_audit(name: str, pred_path: Path, test: pd.DataFrame) -> dict[str, Any]:
    if not pred_path.is_file():
        return {"model": name, "status": "MISSING", "path": str(pred_path)}
    cols = table_columns(pred_path)
    row = resolve_column(cols, ROW_ALIASES, required=True, role=f"{name} prediction row ID")
    gp = resolve_column(cols, TARGET_ALIASES, required=True, role=f"{name} prediction target")
    lab = resolve_column(cols, LABEL_ALIASES, required=True, role=f"{name} prediction label")
    score = resolve_column(cols, SCORE_ALIASES, required=True, role=f"{name} prediction score")
    p = read_table(pred_path, [row, gp, lab, score]).rename(columns={row: "row_i", gp: "target", lab: "label", score: "score"})
    p["label"] = normalize_labels(p["label"])
    p["target"] = p["target"].astype("string").str.strip()
    p["score"] = pd.to_numeric(p["score"], errors="coerce")
    duplicate = int(p.duplicated("row_i").sum())
    merged = test[["row_i", "target", "label"]].merge(p, on="row_i", how="outer", suffixes=("_test", "_pred"), indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    target_mismatch = int((merged.loc[merged["_merge"] == "both", "target_test"].astype(str) != merged.loc[merged["_merge"] == "both", "target_pred"].astype(str)).sum())
    label_mismatch = int((merged.loc[merged["_merge"] == "both", "label_test"].to_numpy() != merged.loc[merged["_merge"] == "both", "label_pred"].to_numpy()).sum())
    nonfinite = int((~np.isfinite(p["score"].to_numpy(float))).sum())
    status = "PASS" if duplicate == missing == target_mismatch == label_mismatch == nonfinite == 0 and len(p) == len(test) else "FAIL"
    return {
        "model": name,
        "path": str(pred_path),
        "status": status,
        "n_rows": len(p),
        "n_test": len(test),
        "duplicate_row_ids": duplicate,
        "missing_or_extra_rows": missing,
        "target_mismatches": target_mismatch,
        "label_mismatches": label_mismatch,
        "nonfinite_scores": nonfinite,
        "n_gp": int(p["target"].nunique()),
        "n_pos": int(p["label"].sum()),
        "n_neg": int((1 - p["label"]).sum()),
    }


def load_per_gp_metrics(name: str, path: Path) -> pd.DataFrame:
    cols = table_columns(path)
    gp = resolve_column(cols, TARGET_ALIASES, required=True, role=f"{name} metrics GP")
    auc = resolve_metric_column(cols, AUC_ALIASES, adjusted=False)
    adj = resolve_metric_column(cols, ADJ_ALIASES, adjusted=True)
    if auc is None or adj is None:
        raise KeyError(f"{name}: unable to resolve AUC/adjusted-logAUC from {cols}")
    df = read_table(path, [gp, auc, adj]).rename(columns={gp: "gp", auc: "auc", adj: "adjusted_logauc"})
    df["model"] = name
    df["gp"] = df["gp"].astype(str)
    df["auc"] = pd.to_numeric(df["auc"], errors="coerce")
    df["adjusted_logauc"] = pd.to_numeric(df["adjusted_logauc"], errors="coerce")
    return df[["model", "gp", "auc", "adjusted_logauc"]]


def coverage_metric_links(coverage: pd.DataFrame, metrics: Mapping[str, Path], outdir: Path, seed: int) -> pd.DataFrame:
    rows = []
    for model, path in metrics.items():
        if not path.is_file():
            rows.append({"model": model, "status": "MISSING_METRICS", "path": str(path)})
            continue
        m = load_per_gp_metrics(model, path)
        if m["gp"].duplicated().any():
            rows.append({
                "model": model,
                "status": "FAIL_DUPLICATE_METRIC_GP",
                "path": str(path),
            })
            continue
        # Map model to the corresponding active/decoy coverage comparisons.
        active_comp = "test_active_to_old_active" if model == "old" else "test_active_to_all_active"
        decoy_comp = "test_decoy_to_all_negative" if model == "both" else "test_decoy_to_old_negative"
        for family in sorted(coverage["coverage_family"].dropna().unique()):
            a = coverage[
                (coverage["comparison"] == active_comp)
                & (coverage["coverage_family"] == family)
            ].add_prefix("active_").rename(columns={"active_gp": "gp"})
            d = coverage[
                (coverage["comparison"] == decoy_comp)
                & (coverage["coverage_family"] == family)
            ].add_prefix("decoy_").rename(columns={"decoy_gp": "gp"})
            expected_gp = set(m["gp"])
            active_gp = set(a["gp"])
            decoy_gp = set(d["gp"])
            if active_gp != expected_gp or decoy_gp != expected_gp:
                rows.append({
                    "model": model,
                    "status": "FAIL_GP_SET_MISMATCH",
                    "coverage_family": family,
                    "n_metric_gp": len(expected_gp),
                    "n_active_coverage_gp": len(active_gp),
                    "n_decoy_coverage_gp": len(decoy_gp),
                    "missing_active_gp": ";".join(sorted(expected_gp - active_gp)),
                    "extra_active_gp": ";".join(sorted(active_gp - expected_gp)),
                    "missing_decoy_gp": ";".join(sorted(expected_gp - decoy_gp)),
                    "extra_decoy_gp": ";".join(sorted(decoy_gp - expected_gp)),
                })
                continue
            joined = m.merge(a, on="gp", how="inner", validate="one_to_one").merge(
                d, on="gp", how="inner", validate="one_to_one"
            )
            joined.to_csv(
                outdir / f"{model}_{family}_coverage_join.tsv",
                sep="\t",
                index=False,
            )
            features = [
                "active_nn_median", "active_nn_p10", "active_fraction_ge_0.5",
                "active_row_scaffold_overlap_fraction",
                "active_unique_scaffold_overlap_fraction",
                "decoy_nn_median", "decoy_nn_p10", "decoy_fraction_ge_0.5",
                "decoy_row_scaffold_overlap_fraction",
                "decoy_unique_scaffold_overlap_fraction",
            ]
            for metric_col in ("auc", "adjusted_logauc"):
                for feat in features:
                    if feat not in joined.columns:
                        continue
                    x = pd.to_numeric(joined[feat], errors="coerce").to_numpy(float)
                    y = pd.to_numeric(joined[metric_col], errors="coerce").to_numpy(float)
                    mask = np.isfinite(x) & np.isfinite(y)
                    if mask.sum() < 5 or np.unique(x[mask]).size < 2:
                        rho = p = math.nan
                    else:
                        res = spearmanr(x[mask], y[mask])
                        rho, p = float(res.statistic), float(res.pvalue)
                    rows.append({
                        "model": model,
                        "status": "PASS",
                        "coverage_family": family,
                        "metric": metric_col,
                        "coverage_feature": feat,
                        "n_gp": int(mask.sum()),
                        "spearman_rho": rho,
                        "spearman_p": p,
                        "warning": "descriptive association on 50 frozen targets; not causal and not a model-selection criterion",
                    })
    return pd.DataFrame(rows)


def factorial_plan(n_pos: int, old_pmd: int, measured: int) -> pd.DataFrame:
    rows = []
    for ratio in (4.22, 10.0, 30.0):
        required = int(round(n_pos * ratio))
        for source in ("PMD_only", "measured_only", "PMD_measured_50_50", "target_balanced_mixture"):
            if source == "PMD_only":
                available = old_pmd
                note = "Old PMDs alone; generate additional DUD-E-style PMDs for expanded actives before this is a fair condition."
            elif source == "measured_only":
                available = measured
                note = "No replacement recommended; if insufficient, this cell is not currently feasible."
            else:
                available = old_pmd + measured
                note = "Feasibility assumes all pools pass leakage/conflict QC; source-specific counts must be matched exactly."
            rows.append({
                "n_positive_fixed": n_pos,
                "negative_to_positive_ratio": ratio,
                "negative_source": source,
                "required_total_negatives": required,
                "currently_known_available_negatives": available,
                "shortfall": max(0, required - available),
                "currently_feasible_without_new_generation": available >= required,
                "note": note,
            })
    return pd.DataFrame(rows)


def environment_report() -> dict[str, Any]:
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "pid": os.getpid(),
        "pbs_jobid": os.environ.get("PBS_JOBID"),
        "pbs_o_workdir": os.environ.get("PBS_O_WORKDIR"),
        "tmpdir": os.environ.get("TMPDIR"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    for module in ("numpy", "pandas", "scipy", "sklearn", "pyarrow", "rdkit", "umap", "pynndescent"):
        try:
            mod = __import__(module)
            report[f"version_{module}"] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            report[f"version_{module}"] = f"NOT_AVAILABLE: {exc}"
    return report


def write_summary(
    outdir: Path,
    preflight: pd.DataFrame,
    prefix: pd.DataFrame,
    fold: pd.DataFrame,
    overlap: pd.DataFrame,
    test_audit: pd.DataFrame,
    domain: pd.DataFrame,
    nn_summary: pd.DataFrame,
    metric_links: pd.DataFrame,
) -> None:
    lines = [
        "# AtomNet root-cause audit summary",
        "",
        "This report is diagnostic. The frozen selected50 labels were not used for training, checkpoint selection, or threshold tuning.",
        "",
        "## Artifact and pipeline controls",
        "",
    ]
    lines.append(f"- Dataset file-size / row-count preflight passed for {int(preflight['all_ok'].sum())}/{len(preflight)} datasets.")
    if len(prefix):
        lines.append(f"- Nested label/fold/voxel prefix parity passed for {int((prefix['status'] == 'PASS').sum())}/{len(prefix)} comparisons.")
    if len(test_audit):
        lines.append(f"- Available raw prediction row-alignment checks passed for {int((test_audit['status'] == 'PASS').sum())}/{len(test_audit)} files.")
    lines += ["", "## Internal validation difficulty", ""]
    for _, row in fold.iterrows():
        lines.append(
            f"- {row['dataset']}: validation exact-molecule overlap={row['val_molecule_overlap_fraction']:.3f}; "
            f"target+molecule overlap={row['val_target_molecule_overlap_fraction']:.3f}; "
            f"Murcko overlap={row['val_scaffold_overlap_fraction']:.3f}."
        )
    lines += ["", "High held-out-fold AUC (>0.9) can coexist with poor frozen-target transfer when the internal fold remains chemically/source-wise easier than the target-held-out benchmark. It is evidence of learnability in the internal distribution, not evidence that the external test path is wrong.", ""]
    lines += ["## Exact train–test overlap", ""]
    for _, row in overlap.iterrows():
        lines.append(
            f"- {row['dataset']}: target+canonical-SMILES intersection={int(row['target_compound_intersection'])}; "
            f"compound-only intersection={int(row['compound_only_intersection'])}."
        )
    lines += ["", "## Chemical coverage and negative-source diagnostics", ""]
    if len(nn_summary):
        global_nn = nn_summary.groupby(
            ["comparison", "coverage_family"], as_index=False
        ).agg(nn_median=("nn_median", "mean"), n_gp=("gp", "nunique"))
        for _, row in global_nn.iterrows():
            lines.append(
                f"- {row['comparison']} [{row['coverage_family']}]: "
                f"mean of GP-level median nearest-neighbour similarity="
                f"{row['nn_median']:.3f} across {int(row['n_gp'])} GP."
            )
    if len(domain):
        for _, row in domain.iterrows():
            if row.get("status") == "PASS":
                lines.append(f"- Descriptor-domain classifier {row['left']} vs {row['right']}: cross-validated AUC={row['descriptor_classifier_auc']:.3f}.")
    lines += [
        "",
        "A higher domain-classifier AUC means the two negative sources are easier to distinguish from simple molecular descriptors. If test decoys are substantially closer to old PMDs than to measured inactives, that supports negative-source mismatch; it does not by itself prove causality.",
        "",
        "## Coverage–performance associations",
        "",
    ]
    if len(metric_links) and "spearman_rho" in metric_links:
        good = metric_links[pd.to_numeric(metric_links["spearman_rho"], errors="coerce").notna()]
        if len(good):
            for _, row in good.sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False).head(8).iterrows():
                lines.append(f"- {row['model']} {row['metric']} vs {row['coverage_feature']}: Spearman rho={row['spearman_rho']:.3f}, n={int(row['n_gp'])}.")
        else:
            lines.append("- Per-GP metric paths were missing or joins had insufficient coverage; no correlation claim was made.")
    else:
        lines.append("- Per-GP metric paths were missing; no correlation claim was made.")
    lines += [
        "",
        "## Decision rule for the next experiment",
        "",
        "1. Any failed old-prefix voxel/label/fold parity control takes precedence over chemical hypotheses: rebuild or retrain the old-only uint8 control first.",
        "2. With parity PASS, large internal fold overlap plus high validation AUC supports an in-distribution validation explanation.",
        "3. Lower test-active nearest-neighbour/scaffold coverage supports insufficient chemical coverage.",
        "4. Better test-decoy match to PMDs than to measured inactives supports negative-source mismatch.",
        "5. The current 3.28:1 and 4.22:1 conditions cannot isolate negative count from source. Run the pre-registered source × ratio factorial only with one architecture, one active set, one split, and validation-selected checkpoints.",
        "",
        "## Claim boundary",
        "",
        "selected50 is a post-hoc AtomNet-aligned diagnostic subset, not an unbiased external benchmark. Repeat the final conclusions on the complete frozen target-held-out pool when available.",
    ]
    (outdir / "REPORT_READY_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def smoke_only(args: argparse.Namespace) -> int:
    roots = {
        "old": Path(args.old_dir),
        "active": Path(args.active_dir),
        "both": Path(args.both_dir),
        "test": Path(args.test_dir),
    }
    result: dict[str, Any] = {"status": "PASS", "paths": {}, "environment": environment_report()}
    try:
        for name in ("old", "active", "both"):
            ds = dataset_paths(name, roots[name])
            meta = read_meta(ds)
            result["paths"][name] = {
                "root": str(ds.root),
                "n_samples": int(meta["n_samples"]),
                "sample_shape": meta["sample_shape"],
                "row_meta_columns": table_columns(ds.row_meta),
            }
        test, manifest = load_test_manifest(roots["test"], Log(Path(args.out) / "smoke.log"))
        result["paths"]["test"] = {"manifest": str(manifest), "n": len(test), "columns": list(test.columns)}
        # Verify RDKit and fingerprint API.
        mat, fps, valid = fp_matrix(["CCO", "c1ccccc1", "CC(=O)O"])
        result["fingerprint_smoke"] = {"n": len(fps), "shape": list(mat.shape), "valid": valid}
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(result, indent=2, default=str))
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 0


def parse_named_path(values: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, raw = value.split("=", 1)
        out[name.strip()] = Path(raw).expanduser()
    return out


def run_selected50_chemistry_phase(
    args: argparse.Namespace,
    out: Path,
    log: Log,
) -> dict[str, Any]:
    """Run selected50 chemistry without touching training artifacts."""
    test, manifest_path = load_test_manifest(
        Path(args.test_dir).expanduser().resolve(), log
    )
    accepted_evidence_arg = (
        args.accepted_recovery_evidence_dir
        or args.historical_chemistry_audit_dir
    )
    historical_dir = (
        Path(accepted_evidence_arg).expanduser().resolve()
        if accepted_evidence_arg
        else None
    )
    test, reconciliation = apply_selected50_structure_recovery(
        test,
        historical_dir,
        manifest_path=manifest_path,
        expected_reconciliation={
            "positive_eligible": 2691,
            "positive_unresolved_total": 9,
            "negative_eligible": 88268,
            "negative_unresolved_total": 0,
            "total_eligible": 90959,
            "total_unresolved": 9,
            "total_rows": 90968,
        }
        if historical_dir is not None
        else None,
    )
    test_counts = {
        "n": len(test),
        "n_pos": int(test["label"].sum()),
        "n_neg": int(test["label"].eq(0).sum()),
        "n_gp": int(test["target"].nunique()),
        "unique_selected50_row_idx": int(test[SELECTED50_ID_COLUMN].nunique()),
        "manifest": str(manifest_path),
    }
    test_counts["pass_expected_selected50"] = (
        test_counts["n"] == 90968
        and test_counts["n_pos"] == 2700
        and test_counts["n_neg"] == 88268
        and test_counts["n_gp"] == 50
        and test_counts["unique_selected50_row_idx"] == 90968
    )
    if not test_counts["pass_expected_selected50"]:
        raise ValueError(f"Frozen selected50 count mismatch: {test_counts}")
    (out / "00_preflight").mkdir(exist_ok=True)
    json_dump(test_counts, out / "00_preflight/frozen_test_counts.json")

    cache = canonicalize_unique(test["raw_smiles"], args.n_jobs, log)
    test = attach_chem_cache(test, cache)
    expected_gps = sorted(test["target"].dropna().astype(str).unique())
    if len(expected_gps) != 50:
        raise ValueError(
            f"Frozen selected50 expected 50 GP, observed {len(expected_gps)}"
        )
    chemistry_audit, missing_structures, gp_availability = (
        selected50_chemistry_tables(test, expected_gps)
    )
    chemistry_audit.to_csv(
        out / "selected50_chemistry_audit.tsv", sep="\t", index=False
    )
    missing_structures.to_csv(
        out / "selected50_missing_structures.tsv", sep="\t", index=False
    )
    gp_availability.to_csv(
        out / "selected50_gp_availability.tsv", sep="\t", index=False
    )
    scientific_status = "PASS" if len(missing_structures) == 0 else "PARTIAL"
    preflight = {
        "scientific_status": scientific_status,
        "technical_status": "CHEMISTRY_PHASE_COMPLETE",
        "allow_partial_chemistry": bool(args.allow_partial_chemistry),
        "stop_after_chemistry": bool(args.stop_after_chemistry),
        "partial_override_used": bool(
            scientific_status == "PARTIAL" and args.allow_partial_chemistry
        ),
        "downstream_started": False,
        "historical_recovery_evidence": (
            str(historical_dir) if historical_dir is not None else None
        ),
        "reconciliation": reconciliation,
        "positive_eligible": int(
            (
                chemistry_audit["label"].eq(1)
                & chemistry_audit["structure_valid"]
            ).sum()
        ),
        "positive_unresolved": int(
            (
                chemistry_audit["label"].eq(1)
                & ~chemistry_audit["structure_valid"]
            ).sum()
        ),
        "negative_eligible": int(
            (
                chemistry_audit["label"].eq(0)
                & chemistry_audit["structure_valid"]
            ).sum()
        ),
        "negative_unresolved": int(
            (
                chemistry_audit["label"].eq(0)
                & ~chemistry_audit["structure_valid"]
            ).sum()
        ),
        "gp_positive_pass": int(
            gp_availability["positive_status"].eq("PASS").sum()
        ),
        "gp_negative_pass": int(
            gp_availability["negative_status"].eq("PASS").sum()
        ),
    }
    json_dump(preflight, out / "chemistry_preflight.json")
    resolved = {
        "allow_partial_chemistry": bool(args.allow_partial_chemistry),
        "stop_after_chemistry": bool(args.stop_after_chemistry),
        "partial_override_used": preflight["partial_override_used"],
        "historical_chemistry_audit_dir": (
            str(historical_dir) if historical_dir is not None else None
        ),
        "accepted_recovery_evidence_dir": (
            str(historical_dir) if historical_dir is not None else None
        ),
        "test_dir": str(Path(args.test_dir).expanduser().resolve()),
    }
    json_dump(resolved, out / "resolved_chemistry_config.json")
    return {
        "test": chemistry_audit,
        "manifest_path": manifest_path,
        "historical_dir": historical_dir,
        "test_counts": test_counts,
        "reconciliation": reconciliation,
        "missing_structures": missing_structures,
        "gp_availability": gp_availability,
        "scientific_status": scientific_status,
        "preflight": preflight,
    }


def apply_chemistry_gate(
    args: argparse.Namespace,
    phase: Mapping[str, Any],
    out: Path,
    log: Log,
) -> int | None:
    """Return an exit code for chemistry stops, or None to start downstream."""
    scientific_status = str(phase["scientific_status"])
    partial_override = bool(
        scientific_status == "PARTIAL" and args.allow_partial_chemistry
    )
    if scientific_status == "PARTIAL" and not args.allow_partial_chemistry:
        result = {
            **dict(phase["preflight"]),
            "scientific_status": "PARTIAL",
            "technical_status": "STOPPED_BY_CHEMISTRY_GATE",
            "partial_override_used": False,
            "downstream_started": False,
            "exit_code": 3,
        }
        json_dump(result, out / "run_summary.json")
        json_dump(result, out / "RUN_STATUS.json")
        log(
            "Chemistry metadata are PARTIAL; rerun with "
            "--allow-partial-chemistry to permit downstream analysis"
        )
        return 3
    if args.stop_after_chemistry:
        result = {
            **dict(phase["preflight"]),
            "scientific_status": scientific_status,
            "technical_status": "COMPLETE",
            "partial_override_used": partial_override,
            "downstream_started": False,
            "exit_code": 0,
        }
        json_dump(result, out / "run_summary.json")
        json_dump(result, out / "RUN_STATUS.json")
        json_dump(result, out / "CHEMISTRY_COMPLETE.json")
        log("Chemistry-only execution completed; downstream work was not started")
        return 0
    preflight = {
        **dict(phase["preflight"]),
        "partial_override_used": partial_override,
        "downstream_started": True,
    }
    json_dump(preflight, out / "chemistry_preflight.json")
    resolved_path = out / "resolved_chemistry_config.json"
    with resolved_path.open(encoding="utf-8") as handle:
        resolved = json.load(handle)
    resolved["partial_override_used"] = partial_override
    resolved["downstream_started"] = True
    json_dump(resolved, resolved_path)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--old-dir", default="")
    p.add_argument("--active-dir", default="")
    p.add_argument("--both-dir", default="")
    p.add_argument("--test-dir", required=True)
    p.add_argument("--original-old-dir", default="", help="Optional historical original old float32 memmap for direct parity against rebuilt old")
    p.add_argument("--out", required=True)
    p.add_argument("--heldout-fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--voxel-sample", type=int, default=2048)
    p.add_argument("--max-reference", type=int, default=250000)
    p.add_argument("--max-query-per-gp", type=int, default=1000)
    p.add_argument("--umap-sample", type=int, default=20000)
    p.add_argument("--domain-cap-per-class", type=int, default=20000)
    p.add_argument("--prediction", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--metrics", action="append", default=[], metavar="NAME=PATH")
    p.add_argument(
        "--historical-chemistry-audit-dir",
        default="",
        help="Deprecated alias for --accepted-recovery-evidence-dir",
    )
    p.add_argument(
        "--accepted-recovery-evidence-dir",
        default="",
        help="Read-only directory containing frozen accepted recovery evidence",
    )
    p.add_argument(
        "--allow-partial-chemistry",
        action="store_true",
        help="Permit downstream chemistry analyses when preflight status is PARTIAL",
    )
    p.add_argument(
        "--stop-after-chemistry",
        action="store_true",
        help="Run selected50 chemistry and its gate without inspecting training artifacts",
    )
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args(argv)

    if (
        args.accepted_recovery_evidence_dir
        and args.historical_chemistry_audit_dir
    ):
        p.error(
            "--accepted-recovery-evidence-dir and "
            "--historical-chemistry-audit-dir are mutually exclusive"
        )
    if args.stop_after_chemistry and args.smoke_only:
        p.error("--stop-after-chemistry and --smoke-only are mutually exclusive")
    if not args.stop_after_chemistry or args.smoke_only:
        missing_training = [
            flag
            for flag, value in (
                ("--old-dir", args.old_dir),
                ("--active-dir", args.active_dir),
                ("--both-dir", args.both_dir),
            )
            if not value
        ]
        if missing_training:
            p.error(
                "normal execution requires " + ", ".join(missing_training)
            )
    if args.smoke_only:
        return smoke_only(args)

    out = Path(args.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        p.error(f"refusing to overwrite nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    json_dump(environment_report(), out / "environment.json")
    status: dict[str, Any] = {"status": "RUNNING", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    json_dump(status, out / "RUN_STATUS.json")

    try:
        log("Starting AtomNet root-cause audit")
        phase = run_selected50_chemistry_phase(args, out, log)
        gate_code = apply_chemistry_gate(args, phase, out, log)
        if gate_code is not None:
            return gate_code
        test = phase["test"]
        manifest_path = phase["manifest_path"]
        historical_dir = phase["historical_dir"]
        test_counts = phase["test_counts"]
        chemistry_reconciliation = phase["reconciliation"]
        missing_structures = phase["missing_structures"]
        gp_availability = phase["gp_availability"]
        chemistry_status = phase["scientific_status"]

        ds = {
            "old": dataset_paths("old", Path(args.old_dir)),
            "active": dataset_paths("active", Path(args.active_dir)),
            "both": dataset_paths("both", Path(args.both_dir)),
        }
        metas = {name: read_meta(x) for name, x in ds.items()}

        preflight_rows = []
        for name in ("old", "active", "both"):
            row = dataset_preflight(ds[name], metas[name])
            row["all_ok"] = bool(row["x_size_ok"] and row["y_size_ok"] and row["row_meta_ok"] and row.get("fold_size_ok", True))
            preflight_rows.append(row)
        preflight = pd.DataFrame(preflight_rows)
        (out / "00_preflight").mkdir(exist_ok=True)
        preflight.to_csv(out / "00_preflight/dataset_preflight.tsv", sep="\t", index=False)
        for name in ds:
            json_dump(metas[name], out / f"00_preflight/{name}_meta.json")
            (out / f"00_preflight/{name}_row_meta_schema.txt").write_text("\n".join(table_columns(ds[name].row_meta)) + "\n")

        expected_counts = {"old": 652364, "active": 823655, "both": 1004804}
        for name, expected in expected_counts.items():
            if int(metas[name]["n_samples"]) != expected:
                log(f"WARNING: {name} n_samples={metas[name]['n_samples']} differs from recorded expected={expected}")

        prefix = prefix_audit(ds, metas, out / "01_prefix_parity", args.voxel_sample, args.seed, log)

        if args.original_old_dir:
            original_result: dict[str, Any]
            try:
                original_ds = dataset_paths("original_old", Path(args.original_old_dir))
                original_meta = read_meta(original_ds)
                if int(original_meta["n_samples"]) != int(metas["old"]["n_samples"]):
                    raise ValueError("original old and rebuilt old n_samples differ")
                n_orig = int(original_meta["n_samples"])
                oy = memmap_1d(original_ds.y_path, dtype_from_name(original_ds.y_path, original_meta, "y_dtype"), n_orig)
                ry = memmap_1d(ds["old"].y_path, dtype_from_name(ds["old"].y_path, metas["old"], "y_dtype"), n_orig)
                ymis, yfirst = compare_prefix_1d(oy, ry, n_orig)
                del oy, ry
                fmis = ffirst = None
                if original_ds.fold_path and ds["old"].fold_path:
                    of = memmap_1d(original_ds.fold_path, dtype_from_name(original_ds.fold_path, original_meta, "fold_dtype"), n_orig)
                    rf = memmap_1d(ds["old"].fold_path, dtype_from_name(ds["old"].fold_path, metas["old"], "fold_dtype"), n_orig)
                    fmis, ffirst = compare_prefix_1d(of, rf, n_orig)
                    del of, rf
                voxel_orig = compare_x_sample(original_ds, original_meta, ds["old"], metas["old"], n_orig, args.voxel_sample, args.seed + 909, log)
                original_result = {
                    "status": "PASS" if ymis == 0 and (fmis in (None, 0)) and voxel_orig["status"] == "PASS" else "FAIL",
                    "original_root": str(original_ds.root),
                    "rebuilt_root": str(ds["old"].root),
                    "label_mismatches": ymis,
                    "first_label_mismatch": yfirst,
                    "fold_mismatches": fmis,
                    "first_fold_mismatch": ffirst,
                    "voxel": voxel_orig,
                }
            except Exception as exc:
                original_result = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "path": args.original_old_dir}
            json_dump(original_result, out / "01_prefix_parity/original_old_vs_rebuilt.json")
        else:
            json_dump({"status": "SKIPPED", "reason": "--original-old-dir not supplied"}, out / "01_prefix_parity/original_old_vs_rebuilt.json")

        tables: dict[str, pd.DataFrame] = {}
        cols: dict[str, ChemColumns] = {}
        for name in ("old", "active", "both"):
            tables[name], cols[name] = load_chem_table(ds[name], metas[name], log)
            json_dump(cols[name].__dict__, out / f"00_preflight/{name}_resolved_columns.json")
        all_raw = [
            raw
            for frame in tables.values()
            for raw in frame["raw_smiles"].dropna().astype(str)
        ]
        cache_path = out / "02_chemistry_cache/molecule_identity_cache.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = canonicalize_unique(all_raw, args.n_jobs, log)
        try:
            cache.to_parquet(cache_path, index=False)
        except Exception:
            cache_path = out / "02_chemistry_cache/molecule_identity_cache.tsv.gz"
            cache.to_csv(cache_path, sep="\t", index=False, compression="gzip")
        for name in tables:
            tables[name] = attach_chem_cache(tables[name], cache)

        chemistry_policy = {
            "selected50_example_id": SELECTED50_ID_COLUMN,
            "selected50_example_id_policy": "required, non-null, unique; never synthesized",
            "positive_original_structure_field": "smiles",
            "positive_modeled_identity_input_field": "canonical_smiles",
            "negative_stable_compound_id_field": "zinc_id",
            "negative_original_structure_field": "decoy_smiles",
            "negative_parent_active_id_field": "compound_chembl_id",
            "negative_parent_active_structure_field": "canonical_smiles",
            "negative_parent_fallback_allowed": False,
            "positive_resolution_precedence": [
                "direct canonical_smiles",
                "original smiles canonicalized",
                "accepted historical exact compound ID",
                "unresolved",
            ],
            "negative_resolution_precedence": [
                "direct decoy_smiles",
                "same-manifest unambiguous zinc_id",
                "accepted historical exact GP + parent + zinc",
                "unresolved",
            ],
            "historical_recovery_evidence": (
                str(historical_dir.resolve()) if historical_dir is not None else None
            ),
            "chemistry_preflight_status": chemistry_status,
            "allow_partial_chemistry": bool(args.allow_partial_chemistry),
            "canonicalization": "RDKit MolFromSmiles then canonical isomeric MolToSmiles",
            "murcko_acyclic_policy": "no scaffold; excluded from scaffold-overlap denominators",
            "morgan": {
                "radius": 2,
                "fp_size": 2048,
                "kind": "bit",
                "include_chirality": True,
                "feature_invariant_setting": "not explicitly configured; RDKit default",
            },
            "coverage_families": [
                "raw_including_cross_target_exact_reuse",
                "novelty_sensitive_exact_match_excluded",
            ],
            "butina_primary_policy": "disabled; legacy candidate-restricted result is not a global cluster analysis",
            "umap_policy": "descriptive only; forbidden for training, checkpoint selection, or model selection",
            "rdkit_version": environment_report().get("version_rdkit"),
            "seed": args.seed,
        }
        json_dump(chemistry_policy, out / "resolved_chemistry_policy.json")
        input_hashes = {
            "selected50_manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "implementation": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
        }
        for name, item in ds.items():
            input_hashes[f"{name}_meta"] = {
                "path": str(item.meta_json),
                "sha256": sha256_file(item.meta_json),
            }
            input_hashes[f"{name}_row_meta"] = {
                "path": str(item.row_meta),
                "sha256": sha256_file(item.row_meta),
            }
        json_dump(input_hashes, out / "input_hashes.json")

        invalid_rows = []
        for name, frame in {**tables, "test": test}.items():
            invalid_rows.append({"dataset": name, "n_rows": len(frame), "n_invalid_or_missing_smiles": int((frame["valid"] != 1).sum())})
        pd.DataFrame(invalid_rows).to_csv(out / "02_chemistry_cache/invalid_smiles_summary.tsv", sep="\t", index=False)

        fold_rows = [internal_fold_audit(name, tables[name], args.heldout_fold) for name in ("old", "active", "both")]
        fold = pd.DataFrame(fold_rows)
        (out / "03_internal_split").mkdir(exist_ok=True)
        fold.to_csv(out / "03_internal_split/internal_fold_overlap.tsv", sep="\t", index=False)
        source_counts = []
        for name, frame in tables.items():
            for split_name, sub in (("train", frame[frame["fold"] != args.heldout_fold]), ("validation", frame[frame["fold"] == args.heldout_fold])):
                for source, g in sub.groupby("source", dropna=False):
                    source_counts.append({"dataset": name, "split": split_name, "source": source, "n": len(g), "n_pos": int(g["label"].sum()), "positive_fraction": float(g["label"].mean())})
        pd.DataFrame(source_counts).to_csv(out / "03_internal_split/source_label_composition.tsv", sep="\t", index=False)

        overlap = pd.DataFrame([exact_train_test_overlap(name, tables[name], test) for name in ("old", "active", "both")])
        (out / "04_train_test_overlap").mkdir(exist_ok=True)
        overlap.to_csv(out / "04_train_test_overlap/exact_overlap.tsv", sep="\t", index=False)

        predictions = parse_named_path(args.prediction)
        test_audits = []
        for name, path in predictions.items():
            try:
                test_audits.append(strict_prediction_audit(name, path, test))
            except Exception as exc:
                test_audits.append({"model": name, "path": str(path), "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
        test_audit = pd.DataFrame(test_audits)
        (out / "05_prediction_alignment").mkdir(exist_ok=True)
        if len(test_audit):
            test_audit.to_csv(out / "05_prediction_alignment/prediction_alignment.tsv", sep="\t", index=False)
        else:
            (out / "05_prediction_alignment/NOT_RUN.txt").write_text("No --prediction NAME=PATH inputs were supplied.\n")

        groups = build_groups(tables["old"], tables["active"], tables["both"], test)
        (out / "06_chemical_coverage").mkdir(exist_ok=True)
        group_counts = []
        for name, g in groups.items():
            group_counts.append({"group": name, "rows_after_target_molecule_dedup": len(g), "unique_molecules": g["canonical_smiles"].nunique(), "n_gp": g["target"].nunique(), "n_scaffolds": g["murcko_scaffold"].nunique()})
        pd.DataFrame(group_counts).to_csv(out / "06_chemical_coverage/group_counts.tsv", sep="\t", index=False)

        # Capped reference/query sets, with saved denominators.
        sample_manifest = []
        sampled_groups: dict[str, pd.DataFrame] = {}
        for i, (name, g) in enumerate(groups.items()):
            if name.startswith("test_"):
                cap = args.max_query_per_gp * max(1, g["target"].nunique())
            else:
                cap = args.max_reference
            sampled = stratified_cap(g, cap, args.seed + i * 31)
            sampled_groups[name] = sampled
            sample_manifest.append({"group": name, "available_rows": len(g), "available_unique_molecules": g["canonical_smiles"].nunique(), "sampled_rows": len(sampled), "cap": cap, "seed": args.seed + i * 31})
        pd.DataFrame(sample_manifest).to_csv(out / "06_chemical_coverage/sampling_manifest.tsv", sep="\t", index=False)

        all_active = pd.concat([sampled_groups["old_active"], sampled_groups["new_active"]], ignore_index=True)
        all_negative = pd.concat([sampled_groups["old_negative"], sampled_groups["new_inactive"]], ignore_index=True)
        comparisons = {
            "test_active_to_old_active": (sampled_groups["test_active"], sampled_groups["old_active"]),
            "test_active_to_all_active": (sampled_groups["test_active"], all_active),
            "test_decoy_to_old_negative": (sampled_groups["test_decoy"], sampled_groups["old_negative"]),
            "test_decoy_to_new_inactive": (sampled_groups["test_decoy"], sampled_groups["new_inactive"]),
            "test_decoy_to_all_negative": (sampled_groups["test_decoy"], all_negative),
        }
        nn_summaries = []
        nn_molecule_tables = []
        scaffold_summaries = []
        nn_methods = {}
        families = (
            ("raw_including_cross_target_exact_reuse", False),
            ("novelty_sensitive_exact_match_excluded", True),
        )
        for i, (comp, (query, ref)) in enumerate(comparisons.items()):
            for family, exclude_exact in families:
                log(f"Nearest-neighbour comparison: {comp}; family={family}")
                nn, method = approximate_nn(
                    ref,
                    query,
                    n_neighbors=5,
                    seed=args.seed + i * 101,
                    n_jobs=args.n_jobs,
                    log=log,
                    exclude_exact_canonical_match=exclude_exact,
                )
                nn_methods[f"{comp}::{family}"] = method
                if not nn.empty:
                    nn_molecule_tables.append(nn.assign(comparison=comp))
                    nn_summaries.append(summarize_nn(nn, comp))
                scaffold_summaries.append(
                    scaffold_coverage(
                        query,
                        ref,
                        comp,
                        exclude_exact_canonical_match=exclude_exact,
                    )
                )
        json_dump(nn_methods, out / "06_chemical_coverage/nn_method_details.json")
        compound_nn = (
            pd.concat(nn_molecule_tables, ignore_index=True)
            if nn_molecule_tables else pd.DataFrame()
        )
        nn_summary = pd.concat(nn_summaries, ignore_index=True) if nn_summaries else pd.DataFrame()
        scaffold_summary = pd.concat(scaffold_summaries, ignore_index=True) if scaffold_summaries else pd.DataFrame()
        if len(compound_nn):
            compound_nn.to_csv(out / "compound_nn_coverage.tsv", sep="\t", index=False)
        if len(nn_summary):
            nn_summary.to_csv(out / "06_chemical_coverage/nearest_neighbor_per_gp.tsv", sep="\t", index=False)
        if len(scaffold_summary):
            scaffold_summary.to_csv(out / "06_chemical_coverage/scaffold_coverage_per_gp.tsv", sep="\t", index=False)

        try:
            umap_result = run_umap(
                sampled_groups,
                out / "06_chemical_coverage",
                args.umap_sample,
                args.seed,
                args.n_jobs,
                log,
            )
        except Exception as exc:
            log(
                "UMAP diagnostic failed; continuing quantitative audit: "
                f"{type(exc).__name__}: {exc}"
            )
            umap_result = {
                "status": "ERROR",
                "nonfatal": True,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        json_dump(umap_result, out / "06_chemical_coverage/umap_summary.json")

        (out / "07_negative_source").mkdir(exist_ok=True)
        domain_rows = [
            domain_classifier(sampled_groups["old_negative"], sampled_groups["test_decoy"], "old_negative_PMD", "test_decoy", args.domain_cap_per_class, args.seed),
            domain_classifier(sampled_groups["new_inactive"], sampled_groups["test_decoy"], "new_measured_inactive", "test_decoy", args.domain_cap_per_class, args.seed + 10),
            domain_classifier(sampled_groups["old_negative"], sampled_groups["new_inactive"], "old_negative_PMD", "new_measured_inactive", args.domain_cap_per_class, args.seed + 20),
            domain_classifier(sampled_groups["old_active"], sampled_groups["new_active"], "old_active", "new_active", args.domain_cap_per_class, args.seed + 30),
        ]
        domain = pd.DataFrame(domain_rows)
        domain.to_csv(out / "07_negative_source/descriptor_domain_classifier.tsv", sep="\t", index=False)

        # Combine nearest-neighbour, scaffold, and candidate-restricted Butina features.
        coverage = nn_summary.copy()
        if len(coverage) and len(scaffold_summary):
            keep_scaffold = [
                "comparison", "coverage_family", "gp",
                "row_scaffold_overlap_fraction",
                "unique_scaffold_overlap_fraction", "n_query_unique_scaffolds",
                "n_query_cyclic_rows", "n_query_acyclic_rows",
                "query_acyclic_fraction", "scaffold_denominator_policy",
            ]
            coverage = coverage.merge(
                scaffold_summary[keep_scaffold],
                on=["comparison", "coverage_family", "gp"],
                how="left",
                validate="one_to_one",
            )
        if len(coverage):
            coverage.to_csv(out / "06_chemical_coverage/coverage_features_per_gp.tsv", sep="\t", index=False)
            coverage.to_csv(out / "per_gp_coverage.tsv", sep="\t", index=False)
        metrics = parse_named_path(args.metrics)
        (out / "08_coverage_performance").mkdir(exist_ok=True)
        coverage_for_link = coverage.copy() if len(coverage) else pd.DataFrame()
        metric_links = coverage_metric_links(coverage_for_link, metrics, out / "08_coverage_performance", args.seed) if metrics and len(coverage_for_link) else pd.DataFrame()
        if len(metric_links):
            metric_links.to_csv(out / "08_coverage_performance/coverage_metric_spearman.tsv", sep="\t", index=False)
        else:
            (out / "08_coverage_performance/NOT_RUN.txt").write_text("No usable --metrics NAME=PATH inputs or no coverage table.\n")

        (out / "09_factorial_plan").mkdir(exist_ok=True)
        plan = factorial_plan(n_pos=192335, old_pmd=631320, measured=181149)
        plan.to_csv(out / "09_factorial_plan/negative_source_ratio_factorial_plan.tsv", sep="\t", index=False)
        plan_meta = {
            "fixed_active_set_positive_count": 192335,
            "ratios": [4.22, 10, 30],
            "source_conditions": ["PMD_only", "measured_only", "PMD_measured_50_50", "target_balanced_mixture"],
            "freeze": ["small AtomNet-like architecture", "expanded active set", "frozen test set", "split IDs", "loss/sampler", "validation-selected checkpoint rule", "training protocol", "metric implementation"],
            "test_access_rule": "Do not choose ratio, source, epoch, seed, or hyperparameters using selected50 labels.",
        }
        json_dump(plan_meta, out / "09_factorial_plan/README.json")

        write_summary(out, preflight, prefix, fold, overlap, test_audit, domain, nn_summary, metric_links)
        run_summary = {
            "status": chemistry_status,
            "frozen_selected50_rows": len(test),
            "expected_gp": 50,
            "availability_rows": len(gp_availability),
            "positive_rows": int(test["label"].sum()),
            "negative_rows": int((1 - test["label"]).sum()),
            "valid_positive_structures": int(
                (test["label"].eq(1) & test["structure_valid"]).sum()
            ),
            "valid_negative_structures": int(
                (test["label"].eq(0) & test["structure_valid"]).sum()
            ),
            "missing_structure_rows": len(missing_structures),
            "gp_positive_pass": int(gp_availability["positive_status"].eq("PASS").sum()),
            "gp_negative_pass": int(gp_availability["negative_status"].eq("PASS").sum()),
            "coverage_families": list(dict(families)),
            "butina_primary_policy": "disabled",
            "umap_policy": "descriptive only",
            "seed": args.seed,
        }
        json_dump(run_summary, out / "run_summary.json")
        status = {
            "status": chemistry_status,
            "completed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "output": str(out),
            "frozen_test_expected_counts_pass": bool(test_counts["pass_expected_selected50"]),
            "dataset_preflight_pass": bool(preflight["all_ok"].all()),
            "prefix_parity_pass": bool((prefix["status"] == "PASS").all()) if len(prefix) else False,
            "prediction_alignment_available": int(len(test_audit)),
            "prediction_alignment_all_pass": bool((test_audit["status"] == "PASS").all()) if len(test_audit) else None,
            "limitations": [
                "Nearest-neighbour reference/query sets may be deterministically capped; see sampling_manifest.tsv.",
                "PyNNDescent candidate search is approximate; returned candidates are exact-Tanimoto reranked.",
                "Butina analysis is candidate-restricted, not a global all-vs-all cluster over millions of molecules.",
                "selected50 is a post-hoc AtomNet-aligned diagnostic subset.",
            ],
        }
        json_dump(status, out / "RUN_COMPLETE.json")
        json_dump(status, out / "RUN_STATUS.json")
        log("Audit completed successfully")
        print(f"RESULT_ROOT={out}")
        return 0
    except Exception as exc:
        status = {
            "status": "FAIL",
            "scientific_status": "UNKNOWN",
            "technical_status": "ERROR",
            "downstream_started": False if args.stop_after_chemistry else None,
            "failed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        if args.stop_after_chemistry:
            json_dump(status, out / "CHEMISTRY_ERROR.json")
        else:
            json_dump(status, out / "RUN_COMPLETE.json")
        json_dump(status, out / "RUN_STATUS.json")
        log(status["error"])
        log(status["traceback"])
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
