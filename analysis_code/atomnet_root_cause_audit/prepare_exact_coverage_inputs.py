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
    "normalize whitespace; canonicalize each populated manifest smiles field "
    "independently with RDKit canonical isomeric SMILES; require agreement when "
    "both are populated; require accepted recovery exactly for rows where both "
    "manifest fields are empty; preserve UNRESOLVED rows as exclusions"
)
PRODUCTION_COUNTS = {
    "manifest_both_present": 2481,
    "manifest_smiles_only": 203,
    "manifest_canonical_only": 0,
    "manifest_both_missing": 16,
    "manifest_agreement_resolved": 2481,
    "manifest_smiles_canonicalized": 203,
    "accepted_recovered": 7,
    "accepted_unresolved": 9,
    "original_positive_rows": 2700,
    "eligible_positive_rows": 2691,
    "excluded_positive_rows": 9,
    "unique_eligible_queries": 2691,
}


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


def reconcile_manifest_chemistry(
    row_id: str, manifest_smiles: str, manifest_canonical_smiles: str
) -> tuple[str | None, str | None]:
    raw = clean(manifest_smiles)
    canonical_raw = clean(manifest_canonical_smiles)
    raw_canonical = None
    canonical_canonical = None
    if raw:
        try:
            raw_canonical = canonicalize_smiles(
                raw, f"selected50_row_idx={row_id} manifest smiles"
            )
        except ValueError as exc:
            raise ValueError(
                f"INVALID_MANIFEST_SMILES: selected50_row_idx={row_id}"
            ) from exc
    if canonical_raw:
        try:
            canonical_canonical = canonicalize_smiles(
                canonical_raw,
                f"selected50_row_idx={row_id} manifest canonical_smiles",
            )
        except ValueError as exc:
            raise ValueError(
                f"INVALID_MANIFEST_CANONICAL_SMILES: selected50_row_idx={row_id}"
            ) from exc
    if raw_canonical is not None and canonical_canonical is not None:
        if raw_canonical != canonical_canonical:
            raise ValueError(
                "CONFLICTING_MANIFEST_SMILES_AND_CANONICAL_SMILES: "
                f"selected50_row_idx={row_id}"
            )
        return raw_canonical, "manifest_smiles_and_canonical_agree"
    if canonical_canonical is not None:
        return canonical_canonical, "manifest_canonical_smiles"
    if raw_canonical is not None:
        return raw_canonical, "manifest_smiles_canonicalized"
    return None, None


def _run_test_hook(event: str, staging: Path, output_root: Path) -> None:
    """Private no-op hook patched only by focused unit tests."""


def validate_production_counts(category_counts: dict[str, int]) -> None:
    mismatches = {
        name: {"expected": expected, "observed": category_counts.get(name, 0)}
        for name, expected in PRODUCTION_COUNTS.items()
        if category_counts.get(name, 0) != expected
    }
    if mismatches:
        raise ValueError(f"production category-count mismatch: {mismatches}")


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
    required_manifest = (
        "selected50_row_idx", "gp", "label", "smiles", "canonical_smiles",
        "compound_chembl_id",
    )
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

    manifest_categories = Counter()
    reconciled: dict[str, tuple[str | None, str | None]] = {}
    for row in positive:
        row_id = clean(row["selected50_row_idx"])
        raw = clean(row["smiles"])
        canonical_raw = clean(row["canonical_smiles"])
        category = (
            "manifest_both_present" if raw and canonical_raw
            else "manifest_smiles_only" if raw
            else "manifest_canonical_only" if canonical_raw
            else "manifest_both_missing"
        )
        manifest_categories[category] += 1
        reconciled[row_id] = reconcile_manifest_chemistry(row_id, raw, canonical_raw)

    recovery_required = {
        row_id for row_id, (smiles, _) in reconciled.items() if smiles is None
    }
    recovery_ids = set(recovery)
    unexpected_recovery = sorted(recovery_ids - recovery_required)
    missing_recovery = sorted(recovery_required - recovery_ids)
    if unexpected_recovery or missing_recovery:
        message = (
            "accepted recovery ID-set mismatch: "
            f"unexpected recovery IDs={unexpected_recovery}; "
            f"missing recovery IDs={missing_recovery}"
        )
        if missing_recovery:
            message += "; MISSING_ACCEPTED_RECOVERY_FOR_STRUCTURELESS_POSITIVE"
        raise ValueError(message)

    frozen_set = set(frozen_gps)
    eligible_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    per_gp_original = Counter()
    resolution_categories = Counter()
    for row in positive:
        row_id, gp = clean(row["selected50_row_idx"]), clean(row["gp"])
        if gp not in frozen_set:
            raise ValueError(f"unexpected query GP {gp!r} at selected50_row_idx={row_id}")
        per_gp_original[gp] += 1
        rec = recovery.get(row_id)
        manifest_raw = clean(row["smiles"])
        manifest_canonical_raw = clean(row["canonical_smiles"])
        smiles, resolution_method = reconciled[row_id]
        recovery_status = "NOT_REQUIRED"
        evidence = json.dumps(
            sorted(evidence_by_row.get(row_id, [])), separators=(",", ":")
        )
        if rec is not None:
            if clean(rec["gp"]) != gp or clean(rec["label"]) not in ("1", "1.0"):
                raise ValueError(f"recovery row identity/label mismatch for selected50_row_idx={row_id}")
            recovery_status = clean(rec["status"])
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
            if recovery_status == "UNRESOLVED":
                resolution_categories["accepted_unresolved"] += 1
                exclusions.append(
                    {
                        "original_row_id": row_id,
                        "selected50_row_idx": row_id,
                        "gp": gp,
                        "compound_id": clean(row["compound_chembl_id"]),
                        "compound_chembl_id": clean(row["compound_chembl_id"]),
                        "manifest_smiles": manifest_raw,
                        "manifest_canonical_smiles": manifest_canonical_raw,
                        "recovery_status": recovery_status,
                        "exclusion_reason": "unresolved_accepted_chemistry_evidence",
                        "evidence_identities": evidence,
                    }
                )
                continue
            if recovery_status != "RECOVERED":
                raise ValueError(
                    f"unsupported recovery status {recovery_status!r} for selected50_row_idx={row_id}"
                )
            smiles = canonical_smiles(
                rec["canonical_smiles"],
                f"selected50_row_idx={row_id} accepted recovery",
            )
            resolution_method = "accepted_recovery"
            resolution_categories["accepted_recovered"] += 1
        elif resolution_method == "manifest_smiles_and_canonical_agree":
            resolution_categories["manifest_agreement_resolved"] += 1
        elif resolution_method == "manifest_smiles_canonicalized":
            resolution_categories["manifest_smiles_canonicalized"] += 1
        elif resolution_method == "manifest_canonical_smiles":
            resolution_categories["manifest_canonical_resolved"] += 1
        assert smiles is not None and resolution_method is not None
        eligible_rows.append(
            {
                "original_row_id": row_id,
                "selected50_row_idx": row_id,
                "gp": gp,
                "canonical_smiles": smiles,
                "compound_id": clean(row["compound_chembl_id"]),
                "compound_chembl_id": clean(row["compound_chembl_id"]),
                "manifest_smiles": manifest_raw,
                "manifest_canonical_smiles": manifest_canonical_raw,
                "chemistry_resolution_method": resolution_method,
                "recovery_status": recovery_status,
                "evidence_identities": evidence,
            }
        )
    if len(eligible_rows) != expected_eligible:
        raise ValueError(
            f"selected50 eligible positive count mismatch: expected {expected_eligible}, observed {len(eligible_rows)}"
        )
    if len(eligible_rows) + len(exclusions) != len(positive):
        raise ValueError("included/excluded selected50 denominator does not reconcile")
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
    per_gp_methods = Counter(
        (row["gp"], row["chemistry_resolution_method"]) for row in eligible_rows
    )
    per_gp_unresolved = Counter(
        row["gp"] for row in exclusions if row["recovery_status"] == "UNRESOLVED"
    )
    gp_summary = [
        {
            "gp": gp,
            "original_positive_rows": per_gp_original[gp],
            "eligible_positive_rows": per_gp_eligible[gp],
            "excluded_positive_rows": per_gp_excluded[gp],
            "unique_eligible_queries": sum(row["gp"] == gp for row in queries),
            "manifest_agreement_resolved": per_gp_methods[
                (gp, "manifest_smiles_and_canonical_agree")
            ],
            "manifest_canonical_resolved": per_gp_methods[
                (gp, "manifest_canonical_smiles")
            ],
            "manifest_smiles_canonicalized": per_gp_methods[
                (gp, "manifest_smiles_canonicalized")
            ],
            "accepted_recovered": per_gp_methods[(gp, "accepted_recovery")],
            "accepted_unresolved": per_gp_unresolved[gp],
        }
        for gp in frozen_gps
    ]
    category_counts = {
        **{name: manifest_categories[name] for name in (
            "manifest_both_present", "manifest_smiles_only",
            "manifest_canonical_only", "manifest_both_missing",
        )},
        **{name: resolution_categories[name] for name in (
            "manifest_agreement_resolved", "manifest_smiles_canonicalized",
            "accepted_recovered", "accepted_unresolved",
        )},
        "original_positive_rows": len(positive),
        "eligible_positive_rows": len(eligible_rows),
        "excluded_positive_rows": len(exclusions),
        "unique_eligible_queries": len(queries),
    }
    if expected_original == 2700 and expected_eligible == 2691:
        validate_production_counts(category_counts)
    meta = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "recovery_path": str(recovery_path),
        "recovery_provenance_path": str(recovery_prov_path),
        "observed_query_gps": sorted({row["gp"] for row in queries}),
        "gps_with_no_eligible_query": [gp for gp in frozen_gps if not per_gp_eligible[gp]],
        "category_counts": category_counts,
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
        **query_meta["category_counts"],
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
            "stable_query_id", "original_row_id", "selected50_row_idx", "gp",
            "canonical_smiles", "compound_id", "compound_chembl_id",
            "manifest_smiles", "manifest_canonical_smiles",
            "chemistry_resolution_method", "recovery_status", "evidence_identities",
        ))
        write_tsv(staging / EXCLUSIONS_NAME, exclusions, (
            "original_row_id", "selected50_row_idx", "gp", "compound_id",
            "compound_chembl_id", "manifest_smiles",
            "manifest_canonical_smiles", "recovery_status", "exclusion_reason",
            "evidence_identities",
        ))
        write_tsv(staging / GP_SUMMARY_NAME, gp_summary, (
            "gp", "original_positive_rows", "eligible_positive_rows",
            "excluded_positive_rows", "unique_eligible_queries",
            "manifest_agreement_resolved", "manifest_canonical_resolved",
            "manifest_smiles_canonicalized", "accepted_recovered",
            "accepted_unresolved",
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
            "category_counts": query_meta["category_counts"],
            **query_meta["category_counts"],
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
