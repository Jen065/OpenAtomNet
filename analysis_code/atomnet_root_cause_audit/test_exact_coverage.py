#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import rdkit  # noqa: F401
except ModuleNotFoundError:
    class _SyntheticGenerator:
        def GetFingerprint(self, molecule: str) -> frozenset[str]:
            return frozenset(
                molecule[index:index + 2] for index in range(max(0, len(molecule) - 1))
            )

    def _mol_from_smiles(value: str) -> str | None:
        return None if value == "not a smiles(" else value

    def _bulk_tanimoto(query: frozenset[str], refs: list[frozenset[str]]) -> list[float]:
        result = []
        for reference in refs:
            union = query | reference
            result.append(0.0 if not union else len(query & reference) / len(union))
        return result

    rdkit_module = types.ModuleType("rdkit")
    chem_module = types.ModuleType("rdkit.Chem")
    fp_module = types.ModuleType("rdkit.Chem.rdFingerprintGenerator")
    data_module = types.ModuleType("rdkit.DataStructs")
    base_module = types.ModuleType("rdkit.rdBase")
    chem_module.MolFromSmiles = _mol_from_smiles
    fp_module.GetMorganGenerator = lambda **_kwargs: _SyntheticGenerator()
    data_module.BulkTanimotoSimilarity = _bulk_tanimoto
    base_module.rdkitVersion = "synthetic-test-stub"
    chem_module.rdFingerprintGenerator = fp_module
    rdkit_module.Chem = chem_module
    rdkit_module.DataStructs = data_module
    rdkit_module.rdBase = base_module
    sys.modules.update({
        "rdkit": rdkit_module,
        "rdkit.Chem": chem_module,
        "rdkit.Chem.rdFingerprintGenerator": fp_module,
        "rdkit.DataStructs": data_module,
        "rdkit.rdBase": base_module,
    })

from exact_coverage_core import (
    exact_blockwise_search, fingerprint_smiles, hash_ids, load_frozen_gps,
    make_morgan_generator, sha256_file, validate_query_table, validate_reference_table,
)
from run_exact_train_test_coverage import (
    _block_paths, block_ranges, parser, prepare_output, run, strict_merge,
    validate_completed_block,
)


def queries(smiles: list[str] | None = None) -> pd.DataFrame:
    smiles = ["CCO", "CCN", "CCC"] if smiles is None else smiles
    return pd.DataFrame({
        "stable_query_id": [f"q{i}" for i in range(len(smiles))],
        "gp": ["GP1"] * len(smiles),
        "canonical_smiles": smiles,
        "chemistry_status": ["PASS"] * len(smiles),
        "original_denominator": [10] * len(smiles),
        "eligible_denominator": [len(smiles)] * len(smiles),
    })


def references(smiles: list[str] | None = None, ids: list[str] | None = None) -> pd.DataFrame:
    smiles = smiles if smiles is not None else ["CCO", "CCCl", "c1ccccc1"]
    ids = ids or [f"r{i}" for i in range(len(smiles))]
    return pd.DataFrame({
        "stable_reference_id": ids,
        "canonical_smiles": smiles,
        "source_pool": ["old_active"] * len(smiles),
    })


class ExactSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.generator, cls.policy = make_morgan_generator()

    def search(self, q: pd.DataFrame, r: pd.DataFrame, block: int = 2) -> pd.DataFrame:
        return exact_blockwise_search(
            q, r, fingerprint_smiles(q.canonical_smiles.tolist(), self.generator),
            fingerprint_smiles(r.canonical_smiles.tolist(), self.generator), block,
        )

    def test_blockwise_equals_bruteforce_all_pairs_and_one_pass_outputs(self) -> None:
        from rdkit import DataStructs

        q, r = queries(), references()
        got = self.search(q, r, 1)
        rfps = fingerprint_smiles(r.canonical_smiles.tolist(), self.generator)
        for row, qfp in zip(got.to_dict("records"),
                            fingerprint_smiles(q.canonical_smiles.tolist(), self.generator)):
            sims = DataStructs.BulkTanimotoSimilarity(qfp, rfps)
            raw = max(sims)
            eligible = [v for v, s in zip(sims, r.canonical_smiles)
                        if s != row["canonical_smiles"]]
            self.assertEqual(row["raw_nn_tanimoto"], raw)
            self.assertEqual(row["nonidentical_nn_tanimoto"], max(eligible))

    def test_exact_match_excluded_before_maximum(self) -> None:
        got = self.search(queries(["CCO"]), references(["CCO", "CCN"]))
        self.assertEqual(got.loc[0, "raw_nn_reference_id"], "r0")
        self.assertEqual(got.loc[0, "nonidentical_nn_reference_id"], "r1")
        self.assertLess(got.loc[0, "nonidentical_nn_tanimoto"], 1.0)

    def test_only_identical_and_empty_references_not_estimable(self) -> None:
        identical = self.search(queries(["CCO"]), references(["CCO"]))
        self.assertEqual(identical.loc[0, "raw_nn_status"], "OK")
        self.assertEqual(identical.loc[0, "nonidentical_nn_status"], "NOT_ESTIMABLE")
        empty = self.search(queries(["CCO"]), references([]))
        self.assertEqual(empty.loc[0, "raw_nn_status"], "NOT_ESTIMABLE")
        self.assertEqual(empty.loc[0, "nonidentical_nn_status"], "NOT_ESTIMABLE")
        self.assertTrue(pd.isna(empty.loc[0, "raw_nn_tanimoto"]))

    def test_tie_uses_lexicographically_smallest_id(self) -> None:
        got = self.search(
            queries(["CCO"]), references(["CCN", "CCN"], ["z-reference", "a-reference"])
        )
        self.assertEqual(got.loc[0, "raw_nn_reference_id"], "a-reference")

    def test_cross_block_tie_uses_lexicographically_smallest_id(self) -> None:
        got = self.search(
            queries(["CCO"]),
            references(
                ["CCN", "c1ccccc1", "CCN"],
                ["z-reference", "middle", "a-reference"],
            ),
            block=2,
        )
        self.assertEqual(got.loc[0, "raw_nn_reference_id"], "a-reference")

    def test_order_and_block_size_invariance(self) -> None:
        q, r = queries(), references()
        baseline = self.search(q, r, 1).sort_values("stable_query_id").reset_index(drop=True)
        changed = self.search(
            q.iloc[::-1].reset_index(drop=True),
            r.iloc[::-1].reset_index(drop=True), 3,
        ).sort_values("stable_query_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(baseline, changed)

    def test_zero_bit_fingerprint_behavior(self) -> None:
        # The empty molecule produces an all-zero Morgan fingerprint in RDKit.
        got = self.search(queries([""]), references(["", "CC"], ["r0", "r1"]))
        self.assertEqual(got.loc[0, "raw_nn_tanimoto"], 0.0)
        self.assertEqual(got.loc[0, "nonidentical_nn_tanimoto"], 0.0)

    def test_duplicate_ids_rejected(self) -> None:
        q = queries(["CC", "CN"])
        q.loc[1, "stable_query_id"] = q.loc[0, "stable_query_id"]
        with self.assertRaisesRegex(ValueError, "duplicate stable_query_id"):
            validate_query_table(q, ["GP1"])
        r = references(["CC", "CN"])
        r.loc[1, "stable_reference_id"] = r.loc[0, "stable_reference_id"]
        with self.assertRaisesRegex(ValueError, "duplicate stable_reference_id"):
            validate_reference_table(r)

    def test_frozen_gp_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gps.txt"
            path.write_text("GP1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_frozen_gps(path)

    def test_invalid_smiles_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "failed to parse"):
            fingerprint_smiles(["not a smiles("], self.generator)

    def test_independent_raw_and_nonidentical_statuses(self) -> None:
        identical = self.search(queries(["CCO"]), references(["CCO"]))
        self.assertEqual(identical.loc[0, "raw_nn_status"], "OK")
        self.assertTrue(pd.isna(identical.loc[0, "raw_nn_failure_reason"]))
        self.assertEqual(identical.loc[0, "nonidentical_nn_status"], "NOT_ESTIMABLE")
        self.assertEqual(
            identical.loc[0, "nonidentical_nn_failure_reason"],
            "NO_NONIDENTICAL_REFERENCE",
        )


@mock.patch("run_exact_train_test_coverage.load_frozen_gps", return_value=["GP1"])
class ExecutionTests(unittest.TestCase):
    def setup_inputs(self, root: Path) -> argparse.Namespace:
        root.mkdir(parents=True, exist_ok=True)
        qpath, rpath, gpath = root / "queries.tsv", root / "references.tsv", root / "gps.txt"
        queries().to_csv(qpath, sep="\t", index=False)
        references().to_csv(rpath, sep="\t", index=False)
        gpath.write_text("GP1\n", encoding="utf-8")
        return argparse.Namespace(
            query_table=qpath, query_sha256=sha256_file(qpath),
            reference_table=rpath, reference_sha256=sha256_file(rpath),
            gp_list=gpath, gp_list_sha256=sha256_file(gpath),
            output_root=root / "output", query_block_size=2,
            reference_block_size=2, resume=False,
        )

    def test_resume_equals_clean_and_valid_blocks_skipped(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.setup_inputs(root)
            run(args)
            before = sha256_file(args.output_root / "blocks/block_000000.tsv")
            marker_before = (args.output_root / "blocks/block_000000.complete.json").stat().st_mtime_ns
            expected = {
                path.relative_to(args.output_root): path.read_bytes()
                for path in args.output_root.rglob("*") if path.is_file()
            }
            args.resume = True
            run(args)
            self.assertEqual(before, sha256_file(args.output_root / "blocks/block_000000.tsv"))
            self.assertEqual(marker_before, (args.output_root / "blocks/block_000000.complete.json").stat().st_mtime_ns)
            observed = {
                path.relative_to(args.output_root): path.read_bytes()
                for path in args.output_root.rglob("*") if path.is_file()
            }
            self.assertEqual(expected, observed)

    def test_corrupt_block_rejected(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            data, marker = _block_paths(args.output_root, 0)
            data.write_bytes(data.read_bytes()[:-3])
            spec = json.loads(marker.read_text())
            with self.assertRaisesRegex(ValueError, "hash"):
                validate_completed_block(data, marker, {
                    key: spec[key] for key in spec
                    if key not in {"output_hash", "observed_query_count", "completion_status"}
                })

    def test_missing_and_overlapping_blocks_rejected(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            blocks = []
            for number, start, end in block_ranges(3, 2):
                _, marker = _block_paths(args.output_root, number)
                value = json.loads(marker.read_text())
                blocks.append({key: value[key] for key in value
                               if key not in {"output_hash", "observed_query_count", "completion_status"}})
            _block_paths(args.output_root, 1)[1].unlink()
            with self.assertRaisesRegex(ValueError, "incomplete|missing"):
                strict_merge(args.output_root, blocks)
            blocks[1]["query_start"] = 1
            with self.assertRaisesRegex(ValueError, "overlapping"):
                strict_merge(args.output_root, blocks)

    def test_nonempty_output_refused(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "file").write_text("x")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                prepare_output(root, False, {"format": "test"})

    def test_changed_query_chemistry_with_unchanged_ids_rejected(
        self, _load_gps: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            changed = queries(["CCCl", "CCN", "CCC"])
            changed.to_csv(args.query_table, sep="\t", index=False)
            args.query_sha256 = sha256_file(args.query_table)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run(args)

    def test_query_and_reference_sha_mismatch_before_output_creation(
        self, _load_gps: mock.Mock
    ) -> None:
        for attribute in ("query_sha256", "reference_sha256"):
            with self.subTest(attribute=attribute), tempfile.TemporaryDirectory() as tmp:
                args = self.setup_inputs(Path(tmp))
                setattr(args, attribute, "0" * 64)
                with self.assertRaisesRegex(ValueError, "input-hash mismatch"):
                    run(args)
                self.assertFalse(args.output_root.exists())

    def test_empty_query_rejected_before_output_creation(
        self, _load_gps: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            queries([]).to_csv(args.query_table, sep="\t", index=False)
            args.query_sha256 = sha256_file(args.query_table)
            with self.assertRaisesRegex(ValueError, "query table is empty"):
                run(args)
            self.assertFalse(args.output_root.exists())

    def test_malformed_marker_json_rejected(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            data, marker = _block_paths(args.output_root, 0)
            marker.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupt block marker"):
                validate_completed_block(data, marker, {})

    def test_marker_output_hash_mismatch_rejected(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            data, marker = _block_paths(args.output_root, 0)
            value = json.loads(marker.read_text())
            value["output_hash"] = "0" * 64
            marker.write_text(json.dumps(value), encoding="utf-8")
            expected = {
                key: value[key] for key in value
                if key not in {"output_hash", "observed_query_count", "completion_status"}
            }
            with self.assertRaisesRegex(ValueError, "output hash"):
                validate_completed_block(data, marker, expected)

    def test_unexpected_extra_block_rejected(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            run(args)
            extra_data, _ = _block_paths(args.output_root, 99)
            extra_data.write_text("unexpected\n", encoding="utf-8")
            blocks = []
            for number in range(2):
                _, marker = _block_paths(args.output_root, number)
                value = json.loads(marker.read_text())
                blocks.append({
                    key: value[key] for key in value
                    if key not in {"output_hash", "observed_query_count", "completion_status"}
                })
            with self.assertRaisesRegex(ValueError, "unexpected"):
                strict_merge(args.output_root, blocks)

    def test_query_block_size_invariance(self, _load_gps: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.setup_inputs(root / "first")
            second = self.setup_inputs(root / "second")
            first.query_block_size = 1
            second.query_block_size = 3
            run(first)
            run(second)
            self.assertEqual(
                (first.output_root / "exact_nn_compound_level.tsv").read_bytes(),
                (second.output_root / "exact_nn_compound_level.tsv").read_bytes(),
            )

    def test_arbitrary_resume_root_rejected_unchanged(
        self, _load_gps: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_inputs(Path(tmp))
            args.output_root.mkdir()
            arbitrary = args.output_root / "keep.txt"
            arbitrary.write_text("unchanged", encoding="utf-8")
            args.resume = True
            with self.assertRaisesRegex(ValueError, "not a recognized"):
                run(args)
            self.assertEqual(arbitrary.read_text(), "unchanged")
            self.assertEqual(sorted(p.name for p in args.output_root.iterdir()), ["keep.txt"])

    def test_production_gp_hash_cannot_be_overridden(
        self, _load_gps: mock.Mock
    ) -> None:
        with self.assertRaises(SystemExit):
            parser().parse_args([
                "--query-table", "q", "--query-sha256", "0",
                "--reference-table", "r", "--reference-sha256", "0",
                "--gp-list", "g", "--gp-list-sha256", "override",
                "--output-root", "out",
            ])


if __name__ == "__main__":
    unittest.main()
