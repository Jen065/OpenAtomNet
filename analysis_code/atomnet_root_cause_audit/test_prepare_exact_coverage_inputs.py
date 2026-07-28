#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("prepare_exact_coverage_inputs", HERE / "prepare_exact_coverage_inputs.py")
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def write_tsv(path: Path, rows: list[dict[str, str]], gz: bool = False) -> None:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class MaterializerTests(unittest.TestCase):
    @staticmethod
    def synthetic_canonical(value: str, source: str) -> str:
        value = mod.clean(value)
        canonical = {
            "C": "C", "CC": "CC", "CCC": "CCC", "CCO": "CCO",
            "OCC": "CCO", "CCN": "CCN",
        }.get(value)
        if canonical is None:
            raise ValueError(f"{source}: missing or invalid canonical SMILES {value!r}")
        return canonical

    def fixture(self, root: Path, shuffle: bool = False) -> argparse.Namespace:
        root.mkdir(parents=True, exist_ok=True)
        bundle, evidence, old = root / "bundle", root / "evidence", root / "old"
        bundle.mkdir(); evidence.mkdir(); old.mkdir()
        manifest = [
            {"selected50_row_idx": "1", "gp": "GP1", "label": "1", "smiles": "OCC", "canonical_smiles": "CCO", "compound_chembl_id": "A"},
            {"selected50_row_idx": "2", "gp": "GP1", "label": "1", "smiles": "CCO", "canonical_smiles": "", "compound_chembl_id": "A"},
            {"selected50_row_idx": "3", "gp": "GP2", "label": "1", "smiles": "", "canonical_smiles": "", "compound_chembl_id": "B"},
            {"selected50_row_idx": "4", "gp": "GP2", "label": "1", "smiles": "", "canonical_smiles": "", "compound_chembl_id": "C"},
            {"selected50_row_idx": "5", "gp": "GP1", "label": "0", "smiles": "CCC", "canonical_smiles": "CCC", "compound_chembl_id": "D"},
            {"selected50_row_idx": "6", "gp": "GP2", "label": "1", "smiles": "", "canonical_smiles": "CCO", "compound_chembl_id": "A"},
        ]
        if shuffle:
            manifest = list(reversed(manifest))
        manifest_path = bundle / "selected50_manifest.tsv.gz"
        write_tsv(manifest_path, manifest, True)
        recovery = [
            {"selected50_row_idx": "3", "gp": "GP2", "label": "1", "compound_chembl_id": "B", "status": "RECOVERED", "canonical_smiles": "CCN"},
            {"selected50_row_idx": "4", "gp": "GP2", "label": "1", "compound_chembl_id": "C", "status": "UNRESOLVED", "canonical_smiles": ""},
        ]
        if shuffle:
            recovery.reverse()
        write_tsv(evidence / "positive_recovery_accepted.tsv", recovery)
        write_tsv(evidence / "positive_recovery_accepted_provenance.tsv", [
            {"selected50_row_idx": "3", "evidence_identity": "e2"},
            {"selected50_row_idx": "3", "evidence_identity": "e1"},
        ])
        (evidence / "input_hashes.json").write_text(json.dumps({
            "frozen_selected50_manifest": {"path": str(manifest_path), "sha256": mod.sha256_file(manifest_path)}
        }), encoding="utf-8")
        refs = [
            {"reference_id": "R2", "canonical_modeled_smiles": "CCC"},
            {"reference_id": "R1", "canonical_modeled_smiles": "C"},
            {"reference_id": "R3", "canonical_modeled_smiles": "CC"},
        ]
        if shuffle:
            refs.reverse()
        write_tsv(old / "old_active_reference_compounds.tsv", refs)
        gp = root / "gps.txt"
        gp.write_text("GP1\nGP2\n", encoding="utf-8")
        return argparse.Namespace(
            selected50_evidence_root=evidence, old_training_chemistry_root=old,
            gp_list=gp, output_root=root / "out",
            expected_selected50_positive_rows=5, expected_eligible_positive_rows=4,
            expected_old_active_references=3, benchmark_query_count=2,
            benchmark_reference_count=2,
        )

    def run_fixture(self, root: Path, shuffle: bool = False) -> tuple[argparse.Namespace, dict]:
        args = self.fixture(root, shuffle)
        with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
            mod, "canonicalize_smiles", self.synthetic_canonical
        ):
            summary = mod.materialize(args)
        return args, summary

    def rows(self, path: Path) -> list[dict[str, str]]:
        return mod.read_tsv(path)[1]

    def mutate_manifest(self, args: argparse.Namespace, mutate) -> None:
        hashes_path = args.selected50_evidence_root / "input_hashes.json"
        hashes = json.loads(hashes_path.read_text())
        path = Path(hashes["frozen_selected50_manifest"]["path"])
        _, rows = mod.read_tsv(path)
        mutate(rows)
        write_tsv(path, rows, True)
        hashes["frozen_selected50_manifest"]["sha256"] = mod.sha256_file(path)
        hashes_path.write_text(json.dumps(hashes), encoding="utf-8")

    def test_aggregation_denominators_exclusions_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args, summary = self.run_fixture(Path(tmp))
            queries = self.rows(args.output_root / mod.QUERY_NAME)
            self.assertEqual(len(queries), 3)
            q = next(row for row in queries if row["gp"] == "GP1" and row["canonical_smiles"] == "CCO")
            self.assertEqual((q["original_row_count"], q["eligible_row_count"]), ("2", "2"))
            self.assertEqual(
                q["stable_query_id"],
                "selected50_active::" + hashlib.sha256(b"GP1\tCCO").hexdigest(),
            )
            prov = self.rows(args.output_root / mod.PROVENANCE_NAME)
            self.assertEqual({r["original_row_id"] for r in prov}, {"1", "2", "3", "6"})
            self.assertTrue(all(r["stable_query_id"] != r["compound_id"] for r in prov))
            self.assertEqual(
                {r["compound_id"] for r in prov if r["canonical_smiles"] == "CCO"},
                {"A"},
            )
            self.assertEqual(json.loads(next(r for r in prov if r["original_row_id"] == "3")["evidence_identities"]), ["e1", "e2"])
            raw_only = next(r for r in prov if r["original_row_id"] == "2")
            self.assertEqual(raw_only["manifest_smiles"], "CCO")
            self.assertEqual(raw_only["manifest_canonical_smiles"], "")
            self.assertEqual(
                raw_only["chemistry_resolution_method"],
                "manifest_smiles_canonicalized",
            )
            self.assertEqual(raw_only["recovery_status"], "NOT_REQUIRED")
            exclusions = self.rows(args.output_root / mod.EXCLUSIONS_NAME)
            self.assertEqual(exclusions[0]["original_row_id"], "4")
            self.assertEqual(exclusions[0]["recovery_status"], "UNRESOLVED")
            self.assertEqual(summary["eligible_positive_rows"] + summary["excluded_positive_rows"], 5)

    def test_manifest_reconciliation_fail_closed_cases(self) -> None:
        cases = (
            (lambda rows: rows[0].update(smiles="CCN"), "CONFLICTING_MANIFEST_SMILES_AND_CANONICAL_SMILES"),
            (lambda rows: rows[0].update(smiles="invalid"), "INVALID_MANIFEST_SMILES"),
            (lambda rows: rows[0].update(canonical_smiles="invalid"), "INVALID_MANIFEST_CANONICAL_SMILES"),
        )
        for mutate, error in cases:
            with self.subTest(error=error):
                self.assert_failure_absent(
                    lambda args, fn=mutate: self.mutate_manifest(args, fn), error
                )

    def test_row_1240_analogue_uses_raw_manifest_without_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            self.mutate_manifest(
                args,
                lambda rows: rows[1].update(
                    selected50_row_idx="1240",
                    gp="GP1",
                    compound_chembl_id="CHEMBL453372",
                    smiles="OCC",
                    canonical_smiles="",
                ),
            )
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                mod.materialize(args)
            row = next(
                item for item in self.rows(args.output_root / mod.PROVENANCE_NAME)
                if item["original_row_id"] == "1240"
            )
            self.assertEqual(row["canonical_smiles"], "CCO")
            self.assertEqual(row["chemistry_resolution_method"], "manifest_smiles_canonicalized")
            self.assertEqual(row["recovery_status"], "NOT_REQUIRED")
            self.assertEqual(
                row["stable_query_id"],
                "selected50_active::" + hashlib.sha256(b"GP1\tCCO").hexdigest(),
            )

    def test_structureless_row_missing_recovery_is_rejected(self) -> None:
        def mutate(args):
            path = args.selected50_evidence_root / "positive_recovery_accepted.tsv"
            _, rows = mod.read_tsv(path)
            write_tsv(path, rows[1:])

        self.assert_failure_absent(
            mutate,
            "missing recovery IDs=\\['3'\\].*MISSING_ACCEPTED_RECOVERY",
        )

    def test_exact_manifest_recovery_set_and_category_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args, summary = self.run_fixture(Path(tmp))
            expected = {
                "manifest_both_present": 1,
                "manifest_smiles_only": 1,
                "manifest_canonical_only": 1,
                "manifest_both_missing": 2,
                "manifest_agreement_resolved": 1,
                "manifest_smiles_canonicalized": 1,
                "accepted_recovered": 1,
                "accepted_unresolved": 1,
                "original_positive_rows": 5,
                "eligible_positive_rows": 4,
                "excluded_positive_rows": 1,
                "unique_eligible_queries": 3,
            }
            self.assertEqual(summary["category_counts"], expected)
            config = json.loads((args.output_root / "resolved_config.json").read_text())
            self.assertEqual(config["category_counts"], expected)

    def test_production_category_mismatch_fails_before_publication(self) -> None:
        counts = dict(mod.PRODUCTION_COUNTS)
        counts["manifest_smiles_only"] -= 1
        with self.assertRaisesRegex(ValueError, "production category-count mismatch"):
            mod.validate_production_counts(counts)

    def test_hash_id_derivation_is_full_lowercase_and_gp_specific(self) -> None:
        digest = hashlib.sha256(b"GP1\tCCO").hexdigest()
        self.assertEqual(digest, mod.hashlib.sha256("GP1\tCCO".encode()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            args, summary = self.run_fixture(Path(tmp))
            queries = self.rows(args.output_root / mod.QUERY_NAME)
            ids = {
                row["gp"]: row["stable_query_id"]
                for row in queries if row["canonical_smiles"] == "CCO"
            }
            self.assertEqual(ids["GP1"], f"selected50_active::{digest}")
            self.assertEqual(
                ids["GP2"],
                "selected50_active::" + hashlib.sha256(b"GP2\tCCO").hexdigest(),
            )
            self.assertNotEqual(ids["GP1"], ids["GP2"])
            for stable_id in ids.values():
                suffix = stable_id.removeprefix("selected50_active::")
                self.assertEqual(len(suffix), 64)
                self.assertRegex(suffix, r"^[0-9a-f]{64}$")
            config = json.loads((args.output_root / "resolved_config.json").read_text())
            self.assertEqual(config["stable_query_id_policy"], mod.STABLE_QUERY_ID_POLICY)
            self.assertEqual(summary["stable_query_id_policy"], mod.STABLE_QUERY_ID_POLICY)

    def test_unrelated_query_does_not_change_existing_ids(self) -> None:
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            args1, _ = self.run_fixture(Path(one))
            args2 = self.fixture(Path(two))
            hashes_path = args2.selected50_evidence_root / "input_hashes.json"
            hashes = json.loads(hashes_path.read_text())
            manifest = Path(hashes["frozen_selected50_manifest"]["path"])
            _, rows = mod.read_tsv(manifest)
            rows.append({
                "selected50_row_idx": "7", "gp": "GP1", "label": "1",
                "smiles": "CCC", "canonical_smiles": "CCC",
                "compound_chembl_id": "UNRELATED",
            })
            write_tsv(manifest, rows, True)
            hashes["frozen_selected50_manifest"]["sha256"] = mod.sha256_file(manifest)
            hashes_path.write_text(json.dumps(hashes), encoding="utf-8")
            args2.expected_selected50_positive_rows = 6
            args2.expected_eligible_positive_rows = 5
            args2.benchmark_query_count = 2
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args2.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                mod.materialize(args2)
            ids1 = {
                (row["gp"], row["canonical_smiles"]): row["stable_query_id"]
                for row in self.rows(args1.output_root / mod.QUERY_NAME)
            }
            ids2 = {
                (row["gp"], row["canonical_smiles"]): row["stable_query_id"]
                for row in self.rows(args2.output_root / mod.QUERY_NAME)
            }
            self.assertEqual(ids1, {key: ids2[key] for key in ids1})

    def test_modified_manifest_bytes_at_recorded_path_rejected_before_output(self) -> None:
        def mutate(args):
            hashes = json.loads(
                (args.selected50_evidence_root / "input_hashes.json").read_text()
            )
            manifest = Path(hashes["frozen_selected50_manifest"]["path"])
            with manifest.open("ab") as handle:
                handle.write(b"\n")

        self.assert_failure_absent(mutate, "manifest hash mismatch")

    def test_raw_only_manifest_row_in_recovery_is_rejected(self) -> None:
        def mutate(args):
            path = args.selected50_evidence_root / "positive_recovery_accepted.tsv"
            _, rows = mod.read_tsv(path)
            rows.append({
                "selected50_row_idx": "1", "gp": "GP1", "label": "1",
                "compound_chembl_id": "A", "status": "RECOVERED",
                "canonical_smiles": "CCN",
            })
            write_tsv(path, rows)

        self.assert_failure_absent(mutate, "unexpected recovery IDs=\\['1'\\]")

    def test_equivalent_manifest_serializations_are_reconciled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                mod.materialize(args)
            matching = [
                row for row in self.rows(args.output_root / mod.QUERY_NAME)
                if row["gp"] == "GP1" and row["canonical_smiles"] == "CCO"
            ]
            self.assertEqual(len(matching), 1)
            config = json.loads((args.output_root / "resolved_config.json").read_text())
            summary = json.loads((args.output_root / mod.SUMMARY_NAME).read_text())
            self.assertEqual(
                config["manifest_recovery_reconciliation_policy"],
                mod.MANIFEST_RECOVERY_RECONCILIATION_POLICY,
            )
            self.assertEqual(
                summary["manifest_recovery_reconciliation_policy"],
                mod.MANIFEST_RECOVERY_RECONCILIATION_POLICY,
            )

    def test_conflicting_recovery_compound_ids_rejected(self) -> None:
        def mutate(args):
            path = args.selected50_evidence_root / "positive_recovery_accepted.tsv"
            _, rows = mod.read_tsv(path)
            rows[0]["compound_chembl_id"] = "OTHER"
            write_tsv(path, rows)

        self.assert_failure_absent(mutate, "CONFLICTING_MANIFEST_RECOVERY_COMPOUND_ID")

    def test_duplicate_recovery_rows_require_normalized_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            path = args.selected50_evidence_root / "positive_recovery_accepted.tsv"
            _, rows = mod.read_tsv(path)
            rows.append({
                **rows[0],
                "gp": f" {rows[0]['gp']} ",
                "compound_chembl_id": f" {rows[0]['compound_chembl_id']} ",
            })
            write_tsv(path, rows)
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                mod.materialize(args)
            self.assertTrue(args.output_root.is_dir())

        def mutate(args):
            path = args.selected50_evidence_root / "positive_recovery_accepted.tsv"
            _, rows = mod.read_tsv(path)
            rows.append({**rows[0], "status": "UNRESOLVED"})
            write_tsv(path, rows)

        self.assert_failure_absent(mutate, "conflicting duplicate recovery rows")

    def test_invalid_recorded_manifest_hash_syntax_rejected(self) -> None:
        for bad_hash in ("a" * 63, "A" * 64, "g" * 64):
            with self.subTest(bad_hash=bad_hash):
                def mutate(args, value=bad_hash):
                    path = args.selected50_evidence_root / "input_hashes.json"
                    data = json.loads(path.read_text())
                    data["frozen_selected50_manifest"]["sha256"] = value
                    path.write_text(json.dumps(data), encoding="utf-8")

                self.assert_failure_absent(
                    mutate, "full 64-character lowercase hexadecimal"
                )

    def assert_failure_absent(self, mutate, pattern: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            mutate(args)
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                with self.assertRaisesRegex(ValueError, pattern):
                    mod.materialize(args)
            self.assertFalse(args.output_root.exists())
            self.assertEqual(list(Path(tmp).glob(".out.staging-*")), [])

    def test_duplicate_and_conflicting_reference_ids_rejected(self) -> None:
        def mutate(args):
            path = args.old_training_chemistry_root / "old_active_reference_compounds.tsv"
            write_tsv(path, [
                {"reference_id": "R", "canonical_modeled_smiles": "C"},
                {"reference_id": "R", "canonical_modeled_smiles": "CC"},
                {"reference_id": "R3", "canonical_modeled_smiles": "CCC"},
            ])
        self.assert_failure_absent(mutate, "conflicting chemistry")

    def test_duplicate_stable_id_rejected(self) -> None:
        def mutate(args):
            path = args.old_training_chemistry_root / "old_active_reference_compounds.tsv"
            write_tsv(path, [
                {"reference_id": "R", "canonical_modeled_smiles": "C"},
                {"reference_id": "R", "canonical_modeled_smiles": "C"},
                {"reference_id": "R3", "canonical_modeled_smiles": "CCC"},
            ])
        self.assert_failure_absent(mutate, "duplicate stable ID")

    def test_invalid_smiles_rejected(self) -> None:
        def mutate(args):
            path = args.old_training_chemistry_root / "old_active_reference_compounds.tsv"
            write_tsv(path, [{"reference_id": "R1", "canonical_modeled_smiles": "not smiles"}] * 3)
        self.assert_failure_absent(mutate, "invalid canonical SMILES")

    def test_missing_reference_id_rejected(self) -> None:
        def mutate(args):
            path = args.old_training_chemistry_root / "old_active_reference_compounds.tsv"
            write_tsv(path, [
                {"reference_id": "", "canonical_modeled_smiles": "C"},
                {"reference_id": "R2", "canonical_modeled_smiles": "CC"},
                {"reference_id": "R3", "canonical_modeled_smiles": "CCC"},
            ])

        self.assert_failure_absent(mutate, "missing stable reference ID")

    def test_duplicate_reference_chemistry_under_different_ids_rejected(self) -> None:
        def mutate(args):
            path = args.old_training_chemistry_root / "old_active_reference_compounds.tsv"
            write_tsv(path, [
                {"reference_id": "R1", "canonical_modeled_smiles": "C"},
                {"reference_id": "R2", "canonical_modeled_smiles": "C"},
                {"reference_id": "R3", "canonical_modeled_smiles": "CCC"},
            ])

        self.assert_failure_absent(mutate, "duplicate canonical old-active structure")

    def test_unexpected_gp_rejected(self) -> None:
        def mutate(args):
            data = json.loads((args.selected50_evidence_root / "input_hashes.json").read_text())
            path = Path(data["frozen_selected50_manifest"]["path"])
            _, rows = mod.read_tsv(path); rows[0]["gp"] = "BAD"; write_tsv(path, rows, True)
            data["frozen_selected50_manifest"]["sha256"] = mod.sha256_file(path)
            (args.selected50_evidence_root / "input_hashes.json").write_text(json.dumps(data))
        self.assert_failure_absent(mutate, "unexpected query GP")

    def test_frozen_gp_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, "frozen GP hash mismatch"):
                mod.materialize(args)
            self.assertFalse(args.output_root.exists())

    def test_count_mismatches(self) -> None:
        self.assert_failure_absent(lambda args: setattr(args, "expected_selected50_positive_rows", 6), "positive count mismatch")
        self.assert_failure_absent(lambda args: setattr(args, "expected_eligible_positive_rows", 5), "eligible positive count mismatch")
        self.assert_failure_absent(lambda args: setattr(args, "expected_old_active_references", 4), "reference count mismatch")

    def test_post_staging_failure_removes_staging_and_preserves_inputs(self) -> None:
        def hook(event, staging, output_root):
            if event == "after_first_staging_write":
                raise RuntimeError("injected post-staging failure")

        self.assert_injected_staging_failure(hook)

    def test_publication_failure_removes_staging_and_preserves_inputs(self) -> None:
        self.assert_injected_staging_failure(
            lambda event, staging, output_root: None,
            publication_failure=True,
        )

    def assert_injected_staging_failure(
        self, hook, publication_failure: bool = False
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            input_paths = sorted(
                path
                for directory in (
                    args.selected50_evidence_root,
                    args.old_training_chemistry_root,
                    args.gp_list.parent / "bundle",
                )
                for path in directory.rglob("*")
                if path.is_file()
            ) + [args.gp_list]
            before = {path: path.read_bytes() for path in input_paths}
            replace_side_effect = (
                RuntimeError("injected publication failure")
                if publication_failure else None
            )
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ), patch.object(mod, "_run_test_hook", side_effect=hook), patch.object(
                mod.os, "replace", side_effect=replace_side_effect
            ):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    mod.materialize(args)
            self.assertFalse(args.output_root.exists())
            self.assertEqual(list(root.glob(".out.staging-*")), [])
            self.assertEqual(before, {path: path.read_bytes() for path in input_paths})

    def test_benchmark_rule(self) -> None:
        rows = [{"id": value} for value in ("z", "a", "m")]
        expected = sorted(sorted(rows, key=lambda r: (hashlib.sha256(r["id"].encode()).hexdigest(), r["id"]))[:2], key=lambda r: r["id"])
        self.assertEqual(mod.benchmark(rows, "id", 2), expected)

    def test_input_order_invariance_and_byte_identical_repetition(self) -> None:
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            args1, _ = self.run_fixture(Path(one), False)
            args2, _ = self.run_fixture(Path(two), True)
            comparable = [mod.QUERY_NAME, mod.REFERENCE_NAME, mod.PROVENANCE_NAME, mod.EXCLUSIONS_NAME, mod.GP_SUMMARY_NAME, "benchmark_query_100.tsv", "benchmark_reference_10000.tsv"]
            for name in comparable:
                self.assertEqual((args1.output_root / name).read_bytes(), (args2.output_root / name).read_bytes(), name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args1, _ = self.run_fixture(root / "a")
            args2 = self.fixture(root / "b")
            args2.output_root = root / "b" / "out"
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args2.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                mod.materialize(args2)
            for name in (mod.QUERY_NAME, mod.REFERENCE_NAME, mod.PROVENANCE_NAME):
                self.assertEqual((args1.output_root / name).read_bytes(), (args2.output_root / name).read_bytes())

    def test_nonempty_output_rejected_and_hashes_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args = self.fixture(root); args.output_root.mkdir(); (args.output_root / "x").write_text("x")
            with patch.object(mod, "EXPECTED_GP_SHA256", mod.sha256_file(args.gp_list)), patch.object(
                mod, "canonicalize_smiles", self.synthetic_canonical
            ):
                with self.assertRaisesRegex(ValueError, "nonempty output root"):
                    mod.materialize(args)
        with tempfile.TemporaryDirectory() as tmp:
            args, _ = self.run_fixture(Path(tmp))
            hashes = json.loads((args.output_root / "output_hashes.json").read_text())
            self.assertTrue(all(mod.sha256_file(args.output_root / name) == value for name, value in hashes.items()))
            summary = json.loads((args.output_root / mod.SUMMARY_NAME).read_text())
            self.assertEqual(summary["output_sha256"]["output_hashes.json"], mod.sha256_file(args.output_root / "output_hashes.json"))


if __name__ == "__main__":
    unittest.main()
