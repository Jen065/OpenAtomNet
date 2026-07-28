#!/usr/bin/env python3
"""Run/resume/merge deterministic exact train--test chemical coverage blocks."""
from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from exact_coverage_core import (
    EXPECTED_GP_SHA256, QUERY_COLUMNS, exact_blockwise_search, fingerprint_smiles,
    hash_ids, hash_json, implementation_hash, load_frozen_gps, make_morgan_generator,
    sha256_file, validate_query_table, validate_reference_table,
)

FINAL_FILES = (
    "exact_nn_compound_level.tsv", "block_manifest.tsv", "failures.tsv",
    "resolved_config.json", "input_hashes.json", "comparison_summary.json",
    "environment.json",
)
RUN_IDENTITY_FILE = "run_identity.json"


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def _atomic_tsv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_bytes(path, frame.to_csv(sep="\t", index=False, lineterminator="\n").encode())


def prepare_output(path: Path, resume: bool, identity: dict[str, Any]) -> None:
    identity_path = path / RUN_IDENTITY_FILE
    if resume:
        if not path.is_dir() or not identity_path.is_file():
            raise ValueError(f"resume root is not a recognized exact-coverage run: {path}")
        try:
            observed = json.loads(identity_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"corrupt run identity: {identity_path}") from exc
        if observed != identity:
            raise ValueError("resume root is incompatible with requested inputs/configuration")
        return
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"refusing nonempty output root: {path}")
    path.mkdir(parents=True, exist_ok=True)
    _atomic_json(identity_path, identity)


def block_ranges(count: int, size: int) -> list[tuple[int, int, int]]:
    if size <= 0:
        raise ValueError("query_block_size must be positive")
    return [(number, start, min(start + size, count))
            for number, start in enumerate(range(0, count, size))]


def _block_paths(root: Path, number: int) -> tuple[Path, Path]:
    stem = f"block_{number:06d}"
    return root / "blocks" / f"{stem}.tsv", root / "blocks" / f"{stem}.complete.json"


def validate_completed_block(
    data_path: Path, marker_path: Path, expected: dict[str, Any],
) -> pd.DataFrame | None:
    if not data_path.exists() and not marker_path.exists():
        return None
    if not data_path.exists() or not marker_path.exists():
        raise ValueError(f"incomplete block pair: {data_path.name}")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"corrupt block marker: {marker_path}") from exc
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError(f"incompatible block {data_path.name}: {key}")
    if marker.get("completion_status") != "COMPLETE":
        raise ValueError(f"block is not complete: {data_path.name}")
    if marker.get("output_hash") != sha256_file(data_path):
        raise ValueError(f"corrupt block output hash: {data_path.name}")
    try:
        frame = pd.read_csv(data_path, sep="\t", dtype=str)
    except Exception as exc:
        raise ValueError(f"corrupt block data: {data_path}") from exc
    ids = frame.get("stable_query_id")
    if ids is None or ids.tolist() != expected["query_ids"]:
        raise ValueError(f"block query IDs mismatch: {data_path.name}")
    if len(frame) != expected["expected_query_count"]:
        raise ValueError(f"block row count mismatch: {data_path.name}")
    return frame


def strict_merge(root: Path, expected_blocks: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    block_dir = root / "blocks"
    known = {f"block_{b['block_number']:06d}" for b in expected_blocks}
    seen_files = {p.name.rsplit(".", 2)[0] for p in block_dir.glob("block_*")}
    extras = sorted(seen_files - known)
    if extras:
        raise ValueError(f"unexpected/overlapping blocks: {extras}")
    frames, markers, all_ids = [], [], []
    previous_end = 0
    for expected in expected_blocks:
        if expected["query_start"] != previous_end or expected["query_end"] < previous_end:
            raise ValueError("missing or overlapping block ranges")
        data_path, marker_path = _block_paths(root, expected["block_number"])
        frame = validate_completed_block(data_path, marker_path, expected)
        if frame is None:
            raise ValueError(f"missing block {expected['block_number']}")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        frames.append(frame)
        markers.append(marker)
        all_ids.extend(frame["stable_query_id"].tolist())
        previous_end = expected["query_end"]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate query IDs across blocks")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), pd.DataFrame(markers)


def run(args: argparse.Namespace) -> None:
    output = args.output_root.resolve()
    input_hashes = {}
    for path, expected, label in (
        (args.query_table, args.query_sha256, "query"),
        (args.reference_table, args.reference_sha256, "reference"),
    ):
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"{label} input-hash mismatch: expected {expected}, observed {observed}")
        input_hashes[label] = observed
    gps = load_frozen_gps(args.gp_list)
    queries = validate_query_table(pd.read_csv(args.query_table, sep="\t", dtype=str), gps)
    references = validate_reference_table(
        pd.read_csv(args.reference_table, sep="\t", dtype=str)
    )
    here = Path(__file__).resolve().parent
    impl_hash = implementation_hash([here / "exact_coverage_core.py", Path(__file__)])
    generator, policy = make_morgan_generator()
    policy_hash = hash_json(policy)
    identity = {
        "format": "atomnet_exact_coverage_run_v1",
        "query_table_sha256": input_hashes["query"],
        "reference_table_sha256": input_hashes["reference"],
        "gp_list_sha256": EXPECTED_GP_SHA256,
        "query_block_size": args.query_block_size,
        "reference_block_size": args.reference_block_size,
        "morgan_policy_hash": policy_hash,
        "implementation_hash": impl_hash,
    }
    prepare_output(output, args.resume, identity)
    query_fps = fingerprint_smiles(queries["canonical_smiles"].tolist(), generator)
    reference_fps = fingerprint_smiles(references["canonical_smiles"].tolist(), generator)
    blocks = []
    for number, start, end in block_ranges(len(queries), args.query_block_size):
        ids = queries.iloc[start:end]["stable_query_id"].tolist()
        blocks.append({
            "block_number": number, "query_start": start, "query_end": end,
            "query_id_hash": hash_ids(ids), "query_ids": ids,
            "query_table_hash": input_hashes["query"],
            "reference_table_hash": input_hashes["reference"],
            "morgan_policy_hash": policy_hash,
            "rdkit_version": policy["rdkit_version"], "implementation_hash": impl_hash,
            "query_block_size": args.query_block_size,
            "reference_block_size": args.reference_block_size,
            "expected_query_count": end - start,
        })
    for spec in blocks:
        data_path, marker_path = _block_paths(output, spec["block_number"])
        if args.resume and validate_completed_block(data_path, marker_path, spec) is not None:
            continue
        part = queries.iloc[spec["query_start"]:spec["query_end"]].reset_index(drop=True)
        result = exact_blockwise_search(
            part, references,
            query_fps[spec["query_start"]:spec["query_end"]],
            reference_fps, args.reference_block_size,
        )
        _atomic_tsv(data_path, result)
        marker = dict(spec)
        marker.update({
            "observed_query_count": len(result), "output_hash": sha256_file(data_path),
            "completion_status": "COMPLETE",
        })
        _atomic_json(marker_path, marker)  # completion marker is deliberately last
    merged, manifest = strict_merge(output, blocks)
    _atomic_tsv(output / "exact_nn_compound_level.tsv", merged)
    _atomic_tsv(output / "block_manifest.tsv", manifest.drop(columns=["query_ids"]))
    failures = merged[
        (merged["raw_nn_status"] != "OK") |
        (merged["nonidentical_nn_status"] != "OK")
    ].copy()
    _atomic_tsv(output / "failures.tsv", failures)
    config = {
        "query_block_size": args.query_block_size,
        "reference_block_size": args.reference_block_size,
        "morgan_policy": policy, "morgan_policy_hash": policy_hash,
        "implementation_hash": impl_hash,
    }
    inputs = {
        "query_table": {"path": str(args.query_table.resolve()), "sha256": args.query_sha256},
        "reference_table": {"path": str(args.reference_table.resolve()), "sha256": input_hashes["reference"]},
        "gp_list": {"path": str(args.gp_list.resolve()), "sha256": EXPECTED_GP_SHA256},
    }
    summary = {
        "query_count": len(queries), "reference_count": len(references),
        "raw_nn_ok_count": int((merged["raw_nn_status"] == "OK").sum()),
        "raw_nn_not_estimable_count": int((merged["raw_nn_status"] == "NOT_ESTIMABLE").sum()),
        "nonidentical_nn_ok_count": int((merged["nonidentical_nn_status"] == "OK").sum()),
        "nonidentical_nn_not_estimable_count": int(
            (merged["nonidentical_nn_status"] == "NOT_ESTIMABLE").sum()
        ),
        "original_denominator_sum": int(queries["original_denominator"].sum()),
        "eligible_denominator_sum": int(queries["eligible_denominator"].sum()),
    }
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "rdkit_version": policy["rdkit_version"],
    }
    for name, value in (
        ("resolved_config.json", config), ("input_hashes.json", inputs),
        ("comparison_summary.json", summary), ("environment.json", environment),
    ):
        _atomic_json(output / name, value)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--query-table", type=Path, required=True)
    result.add_argument("--query-sha256", required=True)
    result.add_argument("--reference-table", type=Path, required=True)
    result.add_argument("--reference-sha256", required=True)
    result.add_argument("--gp-list", type=Path, required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--query-block-size", type=int, default=256)
    result.add_argument("--reference-block-size", type=int, default=65536)
    result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
