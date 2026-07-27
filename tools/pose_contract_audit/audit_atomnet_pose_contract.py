#!/usr/bin/env python3
"""Audit whether AtomNet E1 datasets use raw multi-MODEL Smina poses.

The audit answers four separate questions:

1. Which ligand path was recorded as the resolved voxelisation input?
2. How many MODEL blocks are present in sampled raw PDBQT files?
3. Does the current voxeliser contain explicit MODEL/ENDMDL selection logic?
4. Optional: does the actual voxeliser produce extra ligand occupancy when a
   three-MODEL PDBQT is compared with a first-MODEL-only copy?

The script does not modify source data. It writes machine-readable TSV/JSON
outputs and fails loudly when required columns or files are missing.

Examples
--------
python audit_atomnet_pose_contract.py \
  --voxelizer /path/e1_voxelize_atomtype_plus.py \
  --source old=/path/old_row_meta.parquet \
  --source new_active=/path/new_active_row_meta.parquet \
  --source measured_inactive=/path/final_row_meta.parquet \
  --include-regex measured_inactive=inactive \
  --sample-per-source 1000 \
  --out /path/pose_contract_audit

For a direct two-row voxelisation smoke test, additionally provide:

  --run-voxel-smoke \
  --voxel-smoke-source new_active \
  --origin-cache-root /path/origin_cache \
  --python /path/to/python
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd


RESOLVED_CANDIDATES = (
    "_e1_ligand_path_resolved",
    "e1_ligand_path_resolved",
    "ligand_path_resolved",
)
RAW_CANDIDATES = (
    "dock_raw_path",
    "raw_path",
    "pose_path",
    "pdbqt_path",
)
CLEAN_CANDIDATES = (
    "ligand_clean_path",
    "dock_clean_path",
    "clean_pose_path",
    "pose_clean_path",
)
FILTER_COLUMN_CANDIDATES = (
    "_merged_block",
    "_merged_source",
    "source_block",
    "dataset_block",
    "source",
    "block",
)
GP_CANDIDATES = ("gp", "gene_prefix", "target_gp", "target")
ROW_ID_CANDIDATES = (
    "row_i",
    "sample_id",
    "pair_id",
    "_e1_original_row_index",
    "_merged_global_row_index",
    "compound_chembl_id",
    "zinc_id",
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    path: Path
    include_regex: str | None
    filter_column: str | None


@dataclass
class Reservoir:
    size: int
    rng: random.Random
    seen: int = 0
    items: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.items = []

    def add(self, item: dict[str, Any]) -> None:
        assert self.items is not None
        self.seen += 1
        if self.size <= 0:
            return
        if len(self.items) < self.size:
            self.items.append(item)
            return
        j = self.rng.randrange(self.seen)
        if j < self.size:
            self.items[j] = item


def parse_named(values: Sequence[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag} expects NAME=VALUE, got {value!r}")
        name, raw = value.split("=", 1)
        name = name.strip()
        raw = raw.strip()
        if not name or not raw:
            raise ValueError(f"Invalid {flag} value: {value!r}")
        if name in out:
            raise ValueError(f"Duplicate name {name!r} in {flag}")
        out[name] = raw
    return out


def normalize_path(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "<na>"}:
        return ""
    return os.path.normpath(text)


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower = {str(c).lower(): str(c) for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def read_columns(path: Path) -> list[str]:
    suffixes = "".join(path.suffixes).lower()
    if ".parquet" in suffixes:
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            return list(pd.read_parquet(path).columns)
        return list(pq.ParquetFile(path).schema_arrow.names)
    compression = "gzip" if suffixes.endswith(".gz") else None
    sep = "\t" if ".tsv" in suffixes or ".tab" in suffixes else ","
    return list(pd.read_csv(path, sep=sep, compression=compression, nrows=0).columns)


def iter_batches(path: Path, columns: Sequence[str], batch_size: int) -> Iterator[pd.DataFrame]:
    suffixes = "".join(path.suffixes).lower()
    usecols = list(dict.fromkeys(columns))
    if ".parquet" in suffixes:
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            yield pd.read_parquet(path, columns=usecols)
            return
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=usecols):
            yield batch.to_pandas()
        return

    compression = "gzip" if suffixes.endswith(".gz") else None
    sep = "\t" if ".tsv" in suffixes or ".tab" in suffixes else ","
    for chunk in pd.read_csv(
        path,
        sep=sep,
        compression=compression,
        usecols=usecols,
        chunksize=batch_size,
        low_memory=False,
    ):
        yield chunk


def read_row_by_matching_index(path: Path, row_index: int, batch_size: int) -> pd.Series:
    """Read one full source row by zero-based physical row index."""
    suffixes = "".join(path.suffixes).lower()
    if ".parquet" in suffixes:
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            df = pd.read_parquet(path)
            return df.iloc[row_index].copy()
        parquet = pq.ParquetFile(path)
        offset = 0
        for batch in parquet.iter_batches(batch_size=batch_size):
            frame = batch.to_pandas()
            if offset <= row_index < offset + len(frame):
                return frame.iloc[row_index - offset].copy()
            offset += len(frame)
        raise IndexError(row_index)

    compression = "gzip" if suffixes.endswith(".gz") else None
    sep = "\t" if ".tsv" in suffixes or ".tab" in suffixes else ","
    offset = 0
    for frame in pd.read_csv(
        path,
        sep=sep,
        compression=compression,
        chunksize=batch_size,
        low_memory=False,
    ):
        if offset <= row_index < offset + len(frame):
            return frame.iloc[row_index - offset].copy()
        offset += len(frame)
    raise IndexError(row_index)


def inspect_pdbqt(path: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "pose_path": path,
        "file_exists": False,
        "file_size_bytes": None,
        "model_count": None,
        "endmdl_count": None,
        "effective_model_count": None,
        "total_atom_count": None,
        "first_model_atom_count": None,
        "atom_count_ratio_total_to_first": None,
        "model_atom_counts": None,
        "equal_atom_count_across_models": None,
        "atoms_outside_model_blocks": None,
        "vina_result_lines": None,
        "minimized_affinity_lines": None,
        "read_error": None,
    }
    if not path:
        result["read_error"] = "empty path"
        return result
    p = Path(path)
    if not p.is_file():
        result["read_error"] = "file not found"
        return result
    result["file_exists"] = True
    result["file_size_bytes"] = int(p.stat().st_size)

    model_counts: list[int] = []
    current_model: int | None = None
    model_count = 0
    endmdl_count = 0
    total_atoms = 0
    atoms_outside = 0
    vina_lines = 0
    affinity_lines = 0

    try:
        opener = gzip.open if p.suffix.lower() == ".gz" else open
        with opener(p, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.lstrip()
                if stripped.startswith("MODEL"):
                    model_count += 1
                    model_counts.append(0)
                    current_model = model_count - 1
                    continue
                if stripped.startswith("ENDMDL"):
                    endmdl_count += 1
                    current_model = None
                    continue
                if stripped.startswith("ATOM") or stripped.startswith("HETATM"):
                    total_atoms += 1
                    if current_model is None:
                        atoms_outside += 1
                    else:
                        model_counts[current_model] += 1
                upper = stripped.upper()
                if "VINA RESULT" in upper:
                    vina_lines += 1
                if "MINIMIZEDAFFINITY" in upper or "MINIMIZED AFFINITY" in upper:
                    affinity_lines += 1
    except Exception as exc:  # pragma: no cover - filesystem-specific
        result["read_error"] = repr(exc)
        return result

    if model_count > 0:
        first_atoms = model_counts[0] if model_counts else 0
        effective = model_count
    else:
        first_atoms = total_atoms
        effective = 1 if total_atoms else 0

    ratio = float(total_atoms / first_atoms) if first_atoms else math.nan
    nonzero_model_counts = [count for count in model_counts if count > 0]
    equal_counts = (
        len(set(nonzero_model_counts)) == 1 if len(nonzero_model_counts) > 1 else None
    )
    result.update(
        {
            "model_count": model_count,
            "endmdl_count": endmdl_count,
            "effective_model_count": effective,
            "total_atom_count": total_atoms,
            "first_model_atom_count": first_atoms,
            "atom_count_ratio_total_to_first": ratio,
            "model_atom_counts": json.dumps(model_counts),
            "equal_atom_count_across_models": equal_counts,
            "atoms_outside_model_blocks": atoms_outside,
            "vina_result_lines": vina_lines,
            "minimized_affinity_lines": affinity_lines,
        }
    )
    return result


def static_voxelizer_audit(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=str(path))

    path_lists: list[dict[str, Any]] = []
    parser_functions: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            strings = [
                element.value
                for element in node.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
            if any(value in RAW_CANDIDATES + CLEAN_CANDIDATES for value in strings):
                path_lists.append({"lineno": getattr(node, "lineno", None), "values": strings})
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            constants = [
                child.value
                for child in ast.walk(node)
                if isinstance(child, ast.Constant) and isinstance(child.value, str)
            ]
            joined = "\n".join(constants)
            has_atom = "ATOM" in joined or "HETATM" in joined
            if has_atom:
                parser_functions.append(
                    {
                        "name": node.name,
                        "lineno": node.lineno,
                        "end_lineno": getattr(node, "end_lineno", None),
                        "has_atom_or_hetatm_tokens": True,
                        "has_model_token": "MODEL" in joined,
                        "has_endmdl_token": "ENDMDL" in joined,
                    }
                )

    relevant_terms = (
        "dock_raw_path",
        "ligand_clean_path",
        "_e1_ligand_path_resolved",
        "ATOM",
        "HETATM",
        "MODEL",
        "ENDMDL",
    )
    source_lines = text.splitlines()
    selected_lines: set[int] = set()
    for i, line in enumerate(source_lines, start=1):
        if any(term in line for term in relevant_terms):
            selected_lines.update(range(max(1, i - 3), min(len(source_lines), i + 3) + 1))
    snippets = "\n".join(f"{i:05d}: {source_lines[i-1]}" for i in sorted(selected_lines))

    raw_priority = False
    for item in path_lists:
        values = item["values"]
        if "dock_raw_path" in values:
            raw_index = values.index("dock_raw_path")
            clean_indices = [values.index(value) for value in CLEAN_CANDIDATES if value in values]
            raw_priority = raw_priority or not clean_indices or raw_index < min(clean_indices)

    atom_parsers_without_model_filter = [
        item
        for item in parser_functions
        if not item["has_model_token"] and not item["has_endmdl_token"]
    ]
    result = {
        "voxelizer": str(path),
        "path_candidate_lists": path_lists,
        "dock_raw_path_has_priority": raw_priority,
        "atom_parser_functions": parser_functions,
        "atom_parser_without_model_or_endmdl_logic": bool(atom_parsers_without_model_filter),
        "candidate_functions_without_model_filter": atom_parsers_without_model_filter,
        "interpretation": (
            "Static evidence supports reading all ATOM/HETATM records from the chosen raw PDBQT"
            if raw_priority and atom_parsers_without_model_filter
            else "Static audit is inconclusive; inspect the saved snippets and run the voxel smoke test"
        ),
    }
    return result, snippets


def source_audit(
    spec: SourceSpec,
    sample_size: int,
    seed: int,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if not spec.path.is_file():
        raise FileNotFoundError(f"{spec.name}: {spec.path}")
    columns = read_columns(spec.path)
    resolved_col = first_existing(columns, RESOLVED_CANDIDATES)
    raw_col = first_existing(columns, RAW_CANDIDATES)
    clean_col = first_existing(columns, CLEAN_CANDIDATES)
    gp_col = first_existing(columns, GP_CANDIDATES)
    row_id_col = first_existing(columns, ROW_ID_CANDIDATES)

    filter_col = spec.filter_column
    if spec.include_regex and not filter_col:
        filter_col = first_existing(columns, FILTER_COLUMN_CANDIDATES)
    if filter_col and filter_col not in columns:
        raise KeyError(
            f"{spec.name}: filter column {filter_col!r} absent. Columns={columns}"
        )
    if spec.include_regex and not filter_col:
        raise KeyError(
            f"{spec.name}: --include-regex supplied but no source/block column found. "
            f"Available columns={columns}"
        )
    if not resolved_col and not raw_col:
        raise KeyError(
            f"{spec.name}: neither resolved nor raw ligand path column found. Columns={columns}"
        )

    selected_columns = [
        value
        for value in (resolved_col, raw_col, clean_col, gp_col, row_id_col, filter_col)
        if value
    ]
    regex = re.compile(spec.include_regex, flags=re.IGNORECASE) if spec.include_regex else None
    reservoir = Reservoir(sample_size, random.Random(seed))
    exact_counts: Counter[str] = Counter()
    source_value_counts: Counter[str] = Counter()
    physical_row_index = 0

    for frame in iter_batches(spec.path, selected_columns, batch_size):
        for _, row in frame.iterrows():
            current_index = physical_row_index
            physical_row_index += 1
            if regex is not None and filter_col is not None:
                source_value = str(row.get(filter_col, "") or "")
                source_value_counts[source_value] += 1
                if not regex.search(source_value):
                    continue

            exact_counts["matched_rows"] += 1
            resolved = normalize_path(row.get(resolved_col)) if resolved_col else ""
            raw = normalize_path(row.get(raw_col)) if raw_col else ""
            clean = normalize_path(row.get(clean_col)) if clean_col else ""
            used = resolved or raw
            if resolved:
                exact_counts["resolved_nonmissing"] += 1
            if raw:
                exact_counts["raw_nonmissing"] += 1
            if clean:
                exact_counts["clean_nonmissing"] += 1
            if used:
                exact_counts["used_nonmissing"] += 1
            if used and raw and used == raw:
                exact_counts["used_equals_raw"] += 1
            if used and clean and used == clean:
                exact_counts["used_equals_clean"] += 1
            lower = used.lower()
            if lower.endswith(".dock.clean.pdbqt"):
                exact_counts["used_suffix_clean_pdbqt"] += 1
            elif lower.endswith(".dock.pdbqt") or lower.endswith(".pdbqt"):
                exact_counts["used_suffix_raw_or_pdbqt"] += 1
            elif used:
                exact_counts["used_suffix_other"] += 1

            reservoir.add(
                {
                    "source": spec.name,
                    "physical_row_index": current_index,
                    "row_id": str(row.get(row_id_col, "")) if row_id_col else "",
                    "gp": str(row.get(gp_col, "")) if gp_col else "",
                    "resolved_path": resolved,
                    "dock_raw_path": raw,
                    "clean_path": clean,
                    "used_path": used,
                    "used_equals_raw": bool(used and raw and used == raw),
                    "used_equals_clean": bool(used and clean and used == clean),
                    "filter_value": str(row.get(filter_col, "")) if filter_col else "",
                }
            )

    matched = exact_counts["matched_rows"]
    exact_summary = {
        "source": spec.name,
        "table": str(spec.path),
        "table_columns": columns,
        "physical_rows_scanned": physical_row_index,
        "matched_rows": matched,
        "include_regex": spec.include_regex,
        "filter_column": filter_col,
        "resolved_column": resolved_col,
        "raw_column": raw_col,
        "clean_column": clean_col,
        "gp_column": gp_col,
        "row_id_column": row_id_col,
        **{key: int(value) for key, value in exact_counts.items()},
        "fraction_used_equals_raw": (
            exact_counts["used_equals_raw"] / matched if matched else math.nan
        ),
        "fraction_used_equals_clean": (
            exact_counts["used_equals_clean"] / matched if matched else math.nan
        ),
    }
    assert reservoir.items is not None
    source_context = {
        "source_value_counts": dict(source_value_counts.most_common()),
        "sampled_rows": len(reservoir.items),
    }
    return exact_summary, reservoir.items, source_context


def summarize_pose_samples(frame: pd.DataFrame) -> dict[str, Any]:
    valid = frame[frame["file_exists"] == True].copy()  # noqa: E712
    model_counts = Counter(
        int(value)
        for value in valid["effective_model_count"].dropna().tolist()
    )
    ratios = pd.to_numeric(valid["atom_count_ratio_total_to_first"], errors="coerce")
    ratios = ratios[np.isfinite(ratios)]
    return {
        "sampled_rows": int(len(frame)),
        "files_found": int(len(valid)),
        "files_missing_or_unreadable": int(len(frame) - len(valid)),
        "effective_model_count_distribution": json.dumps(dict(sorted(model_counts.items()))),
        "n_effective_model_count_3": int(model_counts.get(3, 0)),
        "fraction_effective_model_count_3": (
            model_counts.get(3, 0) / len(valid) if len(valid) else math.nan
        ),
        "fraction_effective_model_count_gt1": (
            sum(count for model, count in model_counts.items() if model > 1) / len(valid)
            if len(valid)
            else math.nan
        ),
        "median_total_to_first_atom_ratio": float(ratios.median()) if len(ratios) else math.nan,
        "min_total_to_first_atom_ratio": float(ratios.min()) if len(ratios) else math.nan,
        "max_total_to_first_atom_ratio": float(ratios.max()) if len(ratios) else math.nan,
        "fraction_ratio_close_to_3": (
            float(np.mean(np.isclose(ratios.to_numpy(float), 3.0, atol=0.05)))
            if len(ratios)
            else math.nan
        ),
    }


def write_first_model_only(src: Path, dst: Path) -> None:
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    model_seen = False
    in_first = False
    output: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("MODEL"):
            if model_seen:
                break
            model_seen = True
            in_first = True
            output.append(line)
            continue
        if not model_seen:
            output.append(line)
            continue
        if in_first:
            output.append(line)
            if stripped.startswith("ENDMDL"):
                break
    if not model_seen:
        raise ValueError(f"No MODEL block found in {src}")
    dst.write_text("".join(output), encoding="utf-8")


def run_voxel_smoke(
    source_spec: SourceSpec,
    sampled_rows: list[dict[str, Any]],
    voxelizer: Path,
    python_bin: Path,
    origin_cache_root: Path,
    outdir: Path,
    batch_size: int,
) -> dict[str, Any]:
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in sampled_rows:
        audit = inspect_pdbqt(row["used_path"])
        if audit.get("effective_model_count") == 3 and audit.get("total_atom_count", 0) > 0:
            candidates.append((row, audit))
    if not candidates:
        return {
            "status": "SKIP",
            "reason": "No sampled three-MODEL file available for dynamic smoke test",
        }

    chosen, pose_audit = max(
        candidates,
        key=lambda item: float(item[1].get("atom_count_ratio_total_to_first") or 0.0),
    )
    physical_index = int(chosen["physical_row_index"])
    full_row = read_row_by_matching_index(source_spec.path, physical_index, batch_size)

    smoke_dir = outdir / "voxel_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    raw_path = Path(chosen["used_path"])
    first_only_path = smoke_dir / f"{raw_path.stem}.first_model_only.pdbqt"
    write_first_model_only(raw_path, first_only_path)

    row_multi = full_row.copy()
    row_first = full_row.copy()
    for column in set(RESOLVED_CANDIDATES + RAW_CANDIDATES):
        if column in row_first.index:
            row_multi[column] = str(raw_path)
            row_first[column] = str(first_only_path)
    if "row_i" in row_multi.index:
        row_multi["row_i"] = 0
        row_first["row_i"] = 1
    if "sample_id" in row_multi.index:
        row_multi["sample_id"] = f"{row_multi['sample_id']}__multi"
        row_first["sample_id"] = f"{row_first['sample_id']}__first"

    smoke_table = smoke_dir / "two_row_multimodel_vs_first.parquet"
    pd.DataFrame([row_multi, row_first]).to_parquet(smoke_table, index=False)
    voxel_out = smoke_dir / "voxelizer_output"
    command = [
        str(python_bin),
        str(voxelizer),
        "--in_parquet",
        str(smoke_table),
        "--origin_cache_root",
        str(origin_cache_root),
        "--out_dir",
        str(voxel_out),
        "--split_name",
        "train",
        "--shard_id",
        "0",
        "--n_shards",
        "1",
        "--cube",
        "20.0",
        "--spacing",
        "1.0",
        "--strict",
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    (smoke_dir / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
    (smoke_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (smoke_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        return {
            "status": "FAIL",
            "reason": "voxelizer command failed",
            "returncode": completed.returncode,
            "command": command,
            "stdout": completed.stdout[-2000:],
            "stderr": completed.stderr[-2000:],
        }

    npz_files = sorted((voxel_out / "npz").glob("*.npz"))
    if len(npz_files) != 1:
        return {
            "status": "FAIL",
            "reason": f"Expected one NPZ, found {len(npz_files)}",
            "npz_files": [str(path) for path in npz_files],
        }
    with np.load(npz_files[0]) as data:
        x = np.asarray(data["X"])
    if x.shape[0] != 2:
        return {"status": "FAIL", "reason": f"Expected 2 rows, got X.shape={x.shape}"}

    ligand_multi = x[0, :18]
    ligand_first = x[1, :18]
    extra = int(np.count_nonzero((ligand_multi > 0) & (ligand_first == 0)))
    lost = int(np.count_nonzero((ligand_multi == 0) & (ligand_first > 0)))
    changed = int(np.count_nonzero(ligand_multi != ligand_first))
    multi_nonzero = int(np.count_nonzero(ligand_multi))
    first_nonzero = int(np.count_nonzero(ligand_first))
    return {
        "status": "PASS" if extra > 0 and lost == 0 else "INCONCLUSIVE",
        "source": source_spec.name,
        "physical_row_index": physical_index,
        "gp": chosen.get("gp"),
        "raw_multimodel_path": str(raw_path),
        "first_model_only_path": str(first_only_path),
        "raw_pose_audit": pose_audit,
        "X_shape": list(x.shape),
        "ligand_nonzero_multi": multi_nonzero,
        "ligand_nonzero_first": first_nonzero,
        "extra_ligand_voxels_in_multi": extra,
        "lost_ligand_voxels_in_multi": lost,
        "changed_ligand_voxels": changed,
        "interpretation": (
            "Directly confirms that the current voxelizer includes atoms beyond the first MODEL"
            if extra > 0 and lost == 0
            else "The two tensors did not provide a clean confirmation; inspect outputs"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxelizer", required=True)
    parser.add_argument("--source", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument(
        "--include-regex",
        action="append",
        default=[],
        metavar="NAME=REGEX",
        help="Filter a source table using an automatically detected source/block column",
    )
    parser.add_argument(
        "--filter-column",
        action="append",
        default=[],
        metavar="NAME=COLUMN",
    )
    parser.add_argument("--sample-per-source", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-voxel-smoke", action="store_true")
    parser.add_argument("--voxel-smoke-source", default="new_active")
    parser.add_argument("--origin-cache-root")
    parser.add_argument("--python", dest="python_bin", default=sys.executable)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_per_source <= 0:
        raise ValueError("--sample-per-source must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    sources_raw = parse_named(args.source, "--source")
    includes = parse_named(args.include_regex, "--include-regex")
    filter_columns = parse_named(args.filter_column, "--filter-column")
    unknown = (set(includes) | set(filter_columns)) - set(sources_raw)
    if unknown:
        raise ValueError(f"Filters supplied for unknown sources: {sorted(unknown)}")

    specs = {
        name: SourceSpec(
            name=name,
            path=Path(path).expanduser(),
            include_regex=includes.get(name),
            filter_column=filter_columns.get(name),
        )
        for name, path in sources_raw.items()
    }
    outdir = Path(args.out).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)

    voxelizer_result, snippets = static_voxelizer_audit(Path(args.voxelizer).expanduser())
    (outdir / "voxelizer_static_audit.json").write_text(
        json.dumps(voxelizer_result, indent=2) + "\n", encoding="utf-8"
    )
    (outdir / "voxelizer_relevant_snippets.txt").write_text(snippets + "\n", encoding="utf-8")

    exact_rows: list[dict[str, Any]] = []
    pose_rows: list[dict[str, Any]] = []
    pose_summary_rows: list[dict[str, Any]] = []
    source_contexts: dict[str, Any] = {}
    sampled_by_source: dict[str, list[dict[str, Any]]] = {}

    for source_index, (name, spec) in enumerate(specs.items()):
        exact, sampled, context = source_audit(
            spec,
            sample_size=args.sample_per_source,
            seed=args.seed + source_index,
            batch_size=args.batch_size,
        )
        exact_rows.append(exact)
        source_contexts[name] = context
        sampled_by_source[name] = sampled
        current_pose_rows: list[dict[str, Any]] = []
        for row in sampled:
            audit = inspect_pdbqt(row["used_path"])
            merged = {**row, **audit}
            current_pose_rows.append(merged)
            pose_rows.append(merged)
        frame = pd.DataFrame(current_pose_rows)
        summary = summarize_pose_samples(frame)
        pose_summary_rows.append({"source": name, **summary})

    exact_df = pd.DataFrame(exact_rows)
    pose_df = pd.DataFrame(pose_rows)
    pose_summary_df = pd.DataFrame(pose_summary_rows)
    exact_df.to_csv(outdir / "exact_path_contract_summary.tsv", sep="\t", index=False)
    pose_df.to_csv(
        outdir / "sampled_pose_file_audit.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    pose_summary_df.to_csv(outdir / "pose_model_count_summary.tsv", sep="\t", index=False)
    (outdir / "source_filter_context.json").write_text(
        json.dumps(source_contexts, indent=2) + "\n", encoding="utf-8"
    )

    smoke_result: dict[str, Any] | None = None
    if args.run_voxel_smoke:
        if not args.origin_cache_root:
            raise ValueError("--origin-cache-root is required with --run-voxel-smoke")
        if args.voxel_smoke_source not in specs:
            raise ValueError(
                f"Unknown --voxel-smoke-source {args.voxel_smoke_source!r}; "
                f"available={sorted(specs)}"
            )
        smoke_result = run_voxel_smoke(
            specs[args.voxel_smoke_source],
            sampled_by_source[args.voxel_smoke_source],
            Path(args.voxelizer).expanduser(),
            Path(args.python_bin).expanduser(),
            Path(args.origin_cache_root).expanduser(),
            outdir,
            args.batch_size,
        )
        (outdir / "voxel_smoke_result.json").write_text(
            json.dumps(smoke_result, indent=2) + "\n", encoding="utf-8"
        )

    exact_raw_all = bool(
        len(exact_df)
        and np.allclose(
            pd.to_numeric(exact_df["fraction_used_equals_raw"], errors="coerce"),
            1.0,
            atol=0.0,
            equal_nan=False,
        )
    )
    sampled_multimodel_all = bool(
        len(pose_summary_df)
        and (pd.to_numeric(
            pose_summary_df["fraction_effective_model_count_gt1"], errors="coerce"
        ) > 0.95).all()
    )
    static_all_models = bool(
        voxelizer_result["dock_raw_path_has_priority"]
        and voxelizer_result["atom_parser_without_model_or_endmdl_logic"]
    )
    dynamic_confirmed = smoke_result is not None and smoke_result.get("status") == "PASS"

    if exact_raw_all and sampled_multimodel_all and static_all_models and (
        not args.run_voxel_smoke or dynamic_confirmed
    ):
        status = "CONFIRMED"
        conclusion = (
            "All audited source blocks resolve to raw PDBQT files; sampled files are "
            "predominantly multi-MODEL; and the voxelizer reads ATOM/HETATM records "
            "without MODEL selection. Each pair contributes one voxel row containing "
            "the union/superposition of all poses present in the raw file."
        )
    elif exact_raw_all and static_all_models:
        status = "PARTIALLY_CONFIRMED"
        conclusion = (
            "The path and parser contracts support all-MODEL voxelization, but sampled "
            "MODEL-count distributions are mixed or the dynamic smoke test was inconclusive."
        )
    else:
        status = "MIXED_OR_INCONCLUSIVE"
        conclusion = (
            "The audited sources do not all share a clean raw multi-MODEL contract. "
            "Inspect exact_path_contract_summary.tsv, pose_model_count_summary.tsv, "
            "and voxelizer_relevant_snippets.txt before making a report claim."
        )

    overall = {
        "status": status,
        "exact_all_sources_resolve_to_raw": exact_raw_all,
        "sampled_all_sources_predominantly_multimodel": sampled_multimodel_all,
        "static_voxelizer_supports_all_model_read": static_all_models,
        "dynamic_voxel_smoke_requested": bool(args.run_voxel_smoke),
        "dynamic_voxel_smoke_confirmed": dynamic_confirmed,
        "sample_per_source": args.sample_per_source,
        "conclusion": conclusion,
        "important_scope": (
            "Path-resolution counts are exact for the scanned metadata rows. MODEL-count "
            "distributions are sample-based unless every source file is explicitly audited."
        ),
    }
    (outdir / "OVERALL_CONCLUSION.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    (outdir / "RUN_COMPLETE.json").write_text(
        json.dumps({"status": "PASS", "audit_status": status, "out": str(outdir)}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(overall, indent=2))
    print(f"\nOutputs: {outdir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
