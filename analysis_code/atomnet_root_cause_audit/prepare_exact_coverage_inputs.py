#!/usr/bin/env python3
"""Deterministically materialize exact-coverage query/reference input tables."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

EXPECTED_GP_SHA256 = "3f13845352bd343cd051009af6331ac9b7bce227dc1b481261247f5d8cc64b34"
QUERY_NAME = "selected50_active_queries.tsv"
REFERENCE_NAME = "old_active_references.tsv"
PROVENANCE_NAME = "selected50_active_query_provenance.tsv"
EXCLUSIONS_NAME = "selected50_active_query_exclusions.tsv"
GP_SUMMARY_NAME = "selected50_active_gp_summary.tsv"
SUMMARY_NAME = "materialization_summary.json"
STABLE_QUERY_ID_POLICY = (
    'selected50_active::<full lowercase SHA256 of gp + "\\t" + canonical_smiles>'
)
MANIFEST_RECOVERY_RECONCILIATION_POLICY = (
    "normalize manifest/recovery compound IDs; reject disagreements; canonicalize "
    "both chemistries with RDKit canonical isomeric SMILES; reject chemistry "
    "disagreements; use manifest chemistry when valid, otherwise require RECOVERED "
    "chemistry; preserve UNRESOLVED rows as exclusions"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_ids(ids: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: missing or duplicate header")
        return list(reader.fieldnames), [dict(row) for row in reader]


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def require_columns(columns: Sequence[str], required: Sequence[str], source: str) -> None:
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError(f"{source} missing required columns: {missing}")


def canonicalize_smiles(value: str, source: str) -> str:
    from rdkit import Chem

    value = clean(value)
    molecule = Chem.MolFromSmiles(value) if value else None
    if molecule is None:
        raise ValueError(f"{source}: missing or invalid canonical SMILES {value!r}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def canonical_smiles(value: str, source: str) -> str:
    value = clean(value)
    canonical = canonicalize_smiles(value, source)
    if canonical != value:
        raise ValueError(
            f"{source}: SMILES is parseable but not canonical: {value!r} -> {canonical!r}"
        )
    return value


def _optional_canonical_smiles(value: str, source: str) -> str | None:
    try:
        return canonicalize_smiles(value, source)
    except ValueError:
        return None


def _run_test_hook(event: str, staging: Path, output_root: Path) -> None:
    """Private no-op hook patched only by focused unit tests."""


def load_gps(path: Path) -> tuple[list[str], str]:
    observed_hash = sha256_file(path)
    if observed_hash != EXPECTED_GP_SHA256:
        raise ValueError(
            f"frozen GP hash mismatch: expected {EXPECTED_GP_SHA256}, observed {observed_hash}"
        )
    gps = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if not gps or any(not item for item in gps) or len(gps) != len(set(gps)):
        raise ValueError("frozen GP list is empty or contains blank/duplicate GPs")
    return gps, observed_hash


def _manifest_from_evidence(root: Path) -> tuple[Path, str]:
    data = read_json(root / "input_hashes.json")
    frozen = data.get("frozen_selected50_manifest")
    if not isinstance(frozen, dict) or set(("path", "sha256")) - set(frozen):
        raise ValueError("evidence input_hashes.json lacks frozen_selected50_manifest path/hash")
    path = Path(str(frozen["path"]))
    expected = str(frozen["sha256"])
    if len(expected) != 64 or expected != expected.lower() or any(
        character not in "0123456789abcdef" for character in expected
    ):
        raise ValueError(
            "evidence input_hashes.json frozen selected50 manifest sha256 "
            "must be a full 64-character lowercase hexadecimal digest"
        )
    if not path.is_file():
        raise ValueError(f"recorded frozen selected50 manifest is absent: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"frozen selected50 manifest hash mismatch: expected {expected}, observed {observed}"
        )
    return path, observed


def build_queries(
    evidence_root: Path,
    frozen_gps: Sequence[str],
    expected_original: int,
    expected_eligible: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest_path, manifest_hash = _manifest_from_evidence(evidence_root)
    manifest_columns, manifest = read_tsv(manifest_path)
    required_manifest = ("selected50_row_idx", "gp", "label", "canonical_smiles", "compound_chembl_id")
    require_columns(manifest_columns, required_manifest, str(manifest_path))
    positive = [row for row in manifest if clean(row["label"]) in ("1", "1.0")]
    if len(positive) != expected_original:
        raise ValueError(
            f"selected50 positive count mismatch: expected {expected_original}, observed {len(positive)}"
        )
    row_ids = [clean(row["selected50_row_idx"]) for row in positive]
    if any(not item for item in row_ids) or len(row_ids) != len(set(row_ids)):
        raise ValueError("positive selected50_row_idx values are missing or duplicated")

    recovery_path = evidence_root / "positive_recovery_accepted.tsv"
    recovery_columns, recovery_rows = read_tsv(recovery_path)
    require_columns(
        recovery_columns,
        ("selected50_row_idx", "gp", "label", "compound_chembl_id", "status", "canonical_smiles"),
        str(recovery_path),
    )
    recovery: dict[str, dict[str, str]] = {}
    for row in recovery_rows:
        key = clean(row["selected50_row_idx"])
        if not key:
            raise ValueError("positive recovery rows have missing selected50_row_idx")
        normalized = {name: clean(value) for name, value in row.items()}
        if key in recovery:
            if recovery[key] != normalized:
                raise ValueError(
                    "conflicting duplicate recovery rows for "
                    f"selected50_row_idx={key}"
                )
            continue
        recovery[key] = normalized

    recovery_prov_path = evidence_root / "positive_recovery_accepted_provenance.tsv"
    recovery_prov_columns, recovery_prov_rows = read_tsv(recovery_prov_path)
    require_columns(recovery_prov_columns, ("selected50_row_idx", "evidence_identity"), str(recovery_prov_path))
    evidence_by_row: dict[str, list[str]] = defaultdict(list)
    for row in recovery_prov_rows:
        evidence_by_row[clean(row["selected50_row_idx"])].append(clean(row["evidence_identity"]))

    frozen_set = set(frozen_gps)
    eligible_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    per_gp_original = Counter()
    for row in positive:
        row_id, gp = clean(row["selected50_row_idx"]), clean(row["gp"])
        if gp not in frozen_set:
            raise ValueError(f"unexpected query GP {gp!r} at selected50_row_idx={row_id}")
        per_gp_original[gp] += 1
        rec = recovery.get(row_id)
        manifest_raw = clean(row["canonical_smiles"])
        manifest_smiles = _optional_canonical_smiles(
            manifest_raw, f"selected50_row_idx={row_id} manifest"
        )
        status, reason, source = "ACCEPTED_MANIFEST", "", "frozen_selected50_manifest"
        if rec is not None:
            if clean(rec["gp"]) != gp or clean(rec["label"]) not in ("1", "1.0"):
                raise ValueError(f"recovery row identity/label mismatch for selected50_row_idx={row_id}")
            status = clean(rec["status"])
            manifest_compound_id = clean(row["compound_chembl_id"])
            recovery_compound_id = clean(rec["compound_chembl_id"])
            if (
                manifest_compound_id
                and recovery_compound_id
                and manifest_compound_id != recovery_compound_id
            ):
                raise ValueError(
                    "CONFLICTING_MANIFEST_RECOVERY_COMPOUND_ID: "
                    f"selected50_row_idx={row_id}"
                )
            if status == "UNRESOLVED":
                reason = "unresolved_accepted_chemistry_evidence"
                exclusions.append(
                    {
                        "original_row_id": row_id,
                        "gp": gp,
                        "compound_id": clean(row["compound_chembl_id"]),
                        "reason": reason,
                        "evidence_status": status,
                    }
                )
                continue
            if status != "RECOVERED":
                raise ValueError(
                    f"unsupported recovery status {status!r} for selected50_row_idx={row_id}"
                )
            recovery_smiles = _optional_canonical_smiles(
                rec["canonical_smiles"], f"selected50_row_idx={row_id} recovery"
            )
            if recovery_smiles is None:
                raise ValueError(
                    f"selected50_row_idx={row_id} recovery: missing or invalid canonical SMILES "
                    f"{clean(rec['canonical_smiles'])!r}"
                )
            if manifest_smiles is not None and manifest_smiles != recovery_smiles:
                raise ValueError(
                    "CONFLICTING_MANIFEST_RECOVERY_CHEMISTRY: "
                    f"selected50_row_idx={row_id}"
                )
            smiles = manifest_smiles if manifest_smiles is not None else recovery_smiles
            source = (
                "frozen_selected50_manifest+positive_recovery_accepted.tsv"
                if manifest_smiles is not None
                else "positive_recovery_accepted.tsv"
            )
        else:
            if manifest_smiles is None:
                raise ValueError(
                    "manifest positive lacks accepted recovery for "
                    f"selected50_row_idx={row_id}: missing or invalid canonical SMILES "
                    f"{manifest_raw!r}"
                )
            smiles = manifest_smiles
        eligible_rows.append(
            {
                "original_row_id": row_id,
                "gp": gp,
                "canonical_smiles": smiles,
                "compound_id": clean(row["compound_chembl_id"]),
                "chemistry_status": status,
                "chemistry_evidence_source": source,
                "recovery_status": status if rec is not None else "NOT_REQUIRED",
                "evidence_identities": json.dumps(sorted(evidence_by_row.get(row_id, [])), separators=(",", ":")),
            }
        )
    if len(eligible_rows) != expected_eligible:
        raise ValueError(
            f"selected50 eligible positive count mismatch: expected {expected_eligible}, observed {len(eligible_rows)}"
        )
    if len(eligible_rows) + len(exclusions) != len(positive):
        raise ValueError("included/excluded selected50 denominator does not reconcile")
    extra_recovery = sorted(set(recovery) - set(row_ids))
    if extra_recovery:
        raise ValueError(f"recovery contains rows outside selected50 positives: {extra_recovery[:10]}")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible_rows:
        grouped[(row["gp"], row["canonical_smiles"])].append(row)
    queries: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for (gp, smiles), rows in sorted(grouped.items()):
        digest = hashlib.sha256(f"{gp}\t{smiles}".encode()).hexdigest()
        stable_id = f"selected50_active::{digest}"
        queries.append(
            {
                "stable_query_id": stable_id,
                "gp": gp,
                "canonical_smiles": smiles,
                "chemistry_status": "ACCEPTED",
                "original_row_count": len(rows),
                "eligible_row_count": len(rows),
                "stable_id_policy": STABLE_QUERY_ID_POLICY,
            }
        )
        for row in sorted(rows, key=lambda item: item["original_row_id"]):
            provenance.append({"stable_query_id": stable_id, **row})
    if expected_original == 2700 and expected_eligible == 2691 and len(queries) != 2691:
        raise ValueError(
            "selected50 unique eligible GP+canonical query count mismatch: "
            f"expected 2691, observed {len(queries)}"
        )
    if len({row["stable_query_id"] for row in queries}) != len(queries):
        raise ValueError("stable query ID collision")
    per_gp_eligible = Counter(row["gp"] for row in eligible_rows)
    per_gp_excluded = Counter(row["gp"] for row in exclusions)
    gp_summary = [
        {
            "gp": gp,
            "original_positive_rows": per_gp_original[gp],
            "eligible_positive_rows": per_gp_eligible[gp],
            "excluded_positive_rows": per_gp_excluded[gp],
            "unique_eligible_queries": sum(row["gp"] == gp for row in queries),
        }
        for gp in frozen_gps
    ]
    meta = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "recovery_path": str(recovery_path),
        "recovery_provenance_path": str(recovery_prov_path),
        "observed_query_gps": sorted({row["gp"] for row in queries}),
        "gps_with_no_eligible_query": [gp for gp in frozen_gps if not per_gp_eligible[gp]],
    }
    return queries, provenance, exclusions, gp_summary, meta


def build_references(root: Path, expected_count: int) -> tuple[list[dict[str, str]], Path]:
    path = root / "old_active_reference_compounds.tsv"
    columns, rows = read_tsv(path)
    require_columns(columns, ("reference_id", "canonical_modeled_smiles"), str(path))
    seen: dict[str, str] = {}
    chemistry_to_id: dict[str, str] = {}
    output = []
    for number, row in enumerate(rows, 2):
        stable_id = clean(row["reference_id"])
        if not stable_id:
            raise ValueError(f"{path}:{number}: missing stable reference ID")
        smiles = canonical_smiles(row["canonical_modeled_smiles"], f"{path}:{number}")
        if stable_id in seen:
            qualifier = "conflicting chemistry" if seen[stable_id] != smiles else "duplicate stable ID"
            raise ValueError(f"{qualifier}: {stable_id}")
        if smiles in chemistry_to_id:
            raise ValueError(
                f"duplicate canonical old-active structure: {smiles!r} "
                f"({chemistry_to_id[smiles]!r}, {stable_id!r})"
            )
        seen[stable_id] = smiles
        chemistry_to_id[smiles] = stable_id
        output.append(
            {"stable_reference_id": stable_id, "canonical_smiles": smiles, "source_pool": "old_training_active"}
        )
    if len(output) != expected_count:
        raise ValueError(
            f"old active reference count mismatch: expected {expected_count}, observed {len(output)}"
        )
    return sorted(output, key=lambda row: row["stable_reference_id"]), path


def benchmark(rows: Sequence[dict[str, Any]], id_column: str, count: int) -> list[dict[str, Any]]:
    if count < 0 or count > len(rows):
        raise ValueError(f"benchmark count {count} is outside [0, {len(rows)}]")
    chosen = sorted(
        rows,
        key=lambda row: (hashlib.sha256(str(row[id_column]).encode()).hexdigest(), str(row[id_column])),
    )[:count]
    return sorted(chosen, key=lambda row: str(row[id_column]))


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=False)
        handle.write("\n")


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root.resolve()
    if output_root.exists():
        if output_root.is_dir() and not any(output_root.iterdir()):
            raise ValueError(f"output root already exists (must be absent): {output_root}")
        raise ValueError(f"nonempty output root rejected: {output_root}")
    gps, gp_hash = load_gps(args.gp_list)
    queries, provenance, exclusions, gp_summary, query_meta = build_queries(
        args.selected50_evidence_root, gps,
        args.expected_selected50_positive_rows, args.expected_eligible_positive_rows,
    )
    references, reference_path = build_references(
        args.old_training_chemistry_root, args.expected_old_active_references
    )
    bq = benchmark(queries, "stable_query_id", args.benchmark_query_count)
    br = benchmark(references, "stable_reference_id", args.benchmark_reference_count)
    inputs = {
        str(args.gp_list.resolve()): gp_hash,
        query_meta["manifest_path"]: query_meta["manifest_sha256"],
        str((args.selected50_evidence_root / "input_hashes.json").resolve()): sha256_file(args.selected50_evidence_root / "input_hashes.json"),
        str((args.selected50_evidence_root / "positive_recovery_accepted.tsv").resolve()): sha256_file(args.selected50_evidence_root / "positive_recovery_accepted.tsv"),
        str((args.selected50_evidence_root / "positive_recovery_accepted_provenance.tsv").resolve()): sha256_file(args.selected50_evidence_root / "positive_recovery_accepted_provenance.tsv"),
        str(reference_path.resolve()): sha256_file(reference_path),
    }
    config = {
        "selected50_evidence_root": str(args.selected50_evidence_root.resolve()),
        "old_training_chemistry_root": str(args.old_training_chemistry_root.resolve()),
        "gp_list": str(args.gp_list.resolve()),
        "output_root": str(output_root),
        "expected_selected50_positive_rows": args.expected_selected50_positive_rows,
        "expected_eligible_positive_rows": args.expected_eligible_positive_rows,
        "expected_old_active_references": args.expected_old_active_references,
        "benchmark_query_count": args.benchmark_query_count,
        "benchmark_reference_count": args.benchmark_reference_count,
        "stable_query_id_policy": STABLE_QUERY_ID_POLICY,
        "benchmark_sampling_rule": "sort by SHA256(stable ID), then stable ID; take first N; output sorted by stable ID",
        "manifest_recovery_reconciliation_policy": MANIFEST_RECOVERY_RECONCILIATION_POLICY,
        "frozen_gp_list_sha256": gp_hash,
        "frozen_gp_count": len(gps),
        **query_meta,
    }
    staging: Path | None = None
    try:
        output_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent))
        write_tsv(staging / QUERY_NAME, queries, (
            "stable_query_id", "gp", "canonical_smiles", "chemistry_status",
            "original_row_count", "eligible_row_count", "stable_id_policy",
        ))
        _run_test_hook("after_first_staging_write", staging, output_root)
        write_tsv(staging / REFERENCE_NAME, references, ("stable_reference_id", "canonical_smiles", "source_pool"))
        write_tsv(staging / PROVENANCE_NAME, provenance, (
            "stable_query_id", "original_row_id", "gp", "canonical_smiles", "compound_id",
            "chemistry_status", "chemistry_evidence_source", "recovery_status", "evidence_identities",
        ))
        write_tsv(staging / EXCLUSIONS_NAME, exclusions, (
            "original_row_id", "gp", "compound_id", "reason", "evidence_status",
        ))
        write_tsv(staging / GP_SUMMARY_NAME, gp_summary, (
            "gp", "original_positive_rows", "eligible_positive_rows",
            "excluded_positive_rows", "unique_eligible_queries",
        ))
        write_tsv(staging / "benchmark_query_100.tsv", bq, (
            "stable_query_id", "gp", "canonical_smiles", "chemistry_status",
            "original_row_count", "eligible_row_count", "stable_id_policy",
        ))
        write_tsv(staging / "benchmark_reference_10000.tsv", br, (
            "stable_reference_id", "canonical_smiles", "source_pool",
        ))
        write_json(staging / "input_hashes.json", inputs)
        write_json(staging / "resolved_config.json", config)
        try:
            from rdkit import rdBase
            rdkit_version = rdBase.rdkitVersion
        except ImportError:
            rdkit_version = "unavailable"
        write_json(staging / "environment.json", {
            "python": sys.version.split()[0], "rdkit": rdkit_version,
            "platform": platform.platform(), "implementation_sha256": sha256_file(Path(__file__)),
        })
        hash_names = sorted(path.name for path in staging.iterdir() if path.name not in ("output_hashes.json", SUMMARY_NAME))
        output_hashes = {name: sha256_file(staging / name) for name in hash_names}
        write_json(staging / "output_hashes.json", output_hashes)
        output_hashes["output_hashes.json"] = sha256_file(staging / "output_hashes.json")
        summary = {
            "status": "PASS",
            "original_positive_rows": args.expected_selected50_positive_rows,
            "eligible_positive_rows": len(provenance),
            "excluded_positive_rows": len(exclusions),
            "unique_eligible_queries": len(queries),
            "frozen_gp_count": len(gps),
            "observed_gp_count": len(query_meta["observed_query_gps"]),
            "old_active_reference_count": len(references),
            "benchmark_subset_counts": {"queries": len(bq), "references": len(br)},
            "stable_query_id_policy": STABLE_QUERY_ID_POLICY,
            "manifest_recovery_reconciliation_policy": MANIFEST_RECOVERY_RECONCILIATION_POLICY,
            "validation_failures": [],
            "output_sha256": output_hashes,
        }
        write_json(staging / SUMMARY_NAME, summary)
        _run_test_hook("before_publication", staging, output_root)
        os.replace(staging, output_root)
        staging = None
        return summary
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--selected50-evidence-root", type=Path, required=True)
    result.add_argument("--old-training-chemistry-root", type=Path, required=True)
    result.add_argument("--gp-list", type=Path, required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--expected-selected50-positive-rows", type=int, default=2700)
    result.add_argument("--expected-eligible-positive-rows", type=int, default=2691)
    result.add_argument("--expected-old-active-references", type=int, default=19415)
    result.add_argument("--benchmark-query-count", type=int, default=100)
    result.add_argument("--benchmark-reference-count", type=int, default=10000)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        summary = materialize(args)
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
