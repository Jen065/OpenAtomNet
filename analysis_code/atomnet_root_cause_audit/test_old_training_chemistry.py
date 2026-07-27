#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import unittest
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
import sys
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training_chemistry_contracts import (
    build_old_training_chemistry,
    refuse_nonempty_output,
    stable_reference_id,
    validate_and_align_rows,
    validate_input_path,
)
from materialize_old_training_chemistry import (
    REQUIRED_OUTPUT_FILES,
    materialize,
    validate_completion_contract,
)


HERE = Path(__file__).resolve().parent
PBS_PATH = HERE / "materialize_old_training_chemistry.pbs"
SUBMIT_PATH = HERE / "submit_materialize_old_training_chemistry.sh"

SYNTHETIC_COUNTS = {
    "total_rows": 4,
    "positive_rows": 1,
    "negative_rows": 3,
    "positive_nonmissing_active_ids": 1,
    "positive_nonmissing_original_structures": 1,
    "positive_nonmissing_modeled_structures": 1,
    "positive_unique_compound_ids": 1,
    "positive_unique_canonical_structures": 1,
    "negative_direct_decoy_smiles": 3,
    "negative_missing_structures": 0,
    "negative_parse_failures": 0,
    "negative_conflicting_zinc_ids": 0,
    "negative_unique_zinc_ids": 1,
    "negative_unique_raw_decoy_smiles": 2,
    "negative_unique_canonical_decoy_structures": 1,
    "negative_unique_gp_canonical_decoy_structures": 2,
    "negative_gp": 2,
    "negative_unresolved_rows": 0,
}


def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        {
            "gp": "GP1",
            "compound_chembl_id": "A1",
            "zinc_id": pd.NA,
            "label": 1,
            "smiles": "C(C)O",
            "canonical_smiles": "CCO",
            "decoy_smiles": pd.NA,
            "pair_stem": "A1",
            "ligand_clean_path": "/active/A1.clean.pdbqt",
            "dock_raw_path": "/active/A1.dock.pdbqt",
        },
        {
            "gp": "GP1",
            "compound_chembl_id": "A1",
            "zinc_id": "Z1",
            "label": 0,
            "smiles": pd.NA,
            "canonical_smiles": "CCO",
            "decoy_smiles": "C(C)N",
            "pair_stem": "A1__Z1",
            "ligand_clean_path": "/GP1/A1__Z1.clean.pdbqt",
            "dock_raw_path": "/GP1/A1__Z1.dock.pdbqt",
        },
        {
            "gp": "GP1",
            "compound_chembl_id": "A2",
            "zinc_id": "Z1",
            "label": 0,
            "smiles": pd.NA,
            "canonical_smiles": "CCC",
            "decoy_smiles": "CCN",
            "pair_stem": "A2__Z1",
            "ligand_clean_path": "/GP1/A2__Z1.clean.pdbqt",
            "dock_raw_path": "/GP1/A2__Z1.dock.pdbqt",
        },
        {
            "gp": "GP2",
            "compound_chembl_id": "A3",
            "zinc_id": "Z1",
            "label": 0,
            "smiles": pd.NA,
            "canonical_smiles": "CCCl",
            "decoy_smiles": "CCN",
            "pair_stem": "A3__Z1",
            "ligand_clean_path": "/GP2/A3__Z1.clean.pdbqt",
            "dock_raw_path": "/GP2/A3__Z1.dock.pdbqt",
        },
    ]
    source = pd.DataFrame(rows)
    source["gp_keyaudit"] = source["gp"]
    source["compound_chembl_id_keyaudit"] = source["compound_chembl_id"]
    source["zinc_id_keyaudit"] = source["zinc_id"]
    source["label_keyaudit"] = source["label"]
    meta = source.copy()
    meta["_old_rebuild_row_offset"] = [10, 11, 12, 13]
    meta["_e1_original_row_index"] = [10, 11, 12, 13]
    meta["_e1_status"] = "OK"
    meta["_old_rebuild_source_shard"] = "shard_0000"
    meta["_e1_ligand_path_resolved"] = meta["dock_raw_path"]
    return source, meta


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tiny_inputs(
    root: Path,
    source: pd.DataFrame | None = None,
    meta_frame: pd.DataFrame | None = None,
) -> tuple[Path, Path, Path]:
    default_source, default_meta = synthetic_frames()
    source = default_source if source is None else source
    meta_frame = default_meta if meta_frame is None else meta_frame
    sample_path = root / "sample.parquet"
    row_meta_path = root / "row_meta.parquet"
    meta_path = root / "meta.json"
    source.to_parquet(sample_path, index=False)
    meta_frame.to_parquet(row_meta_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "n_samples": SYNTHETIC_COUNTS["total_rows"],
                "label_counts": {
                    "0": SYNTHETIC_COUNTS["negative_rows"],
                    "1": SYNTHETIC_COUNTS["positive_rows"],
                },
                "source_sample_index": str(sample_path.resolve()),
                "row_meta_parquet": str(row_meta_path.resolve()),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return sample_path, row_meta_path, meta_path


def pbs_test_environment(
    root: Path, fake_materializer: Path, stamp: str = "20000101T000000Z"
) -> tuple[dict[str, str], Path]:
    repository = root / "repository"
    run_base = root / "runs"
    repository.mkdir()
    run_base.mkdir()
    sample = root / "sample.parquet"
    row_meta = root / "row_meta.parquet"
    meta_json = root / "meta.json"
    for path in (sample, row_meta, meta_json):
        path.write_text("synthetic\n", encoding="utf-8")
    fake_python = root / "fake_python"
    fake_python.write_text(
        f"#!/bin/bash\nexec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    fake_validator = root / "fake_validator.py"
    fake_validator.write_text(
        "def validate_completion_contract(path):\n"
        "    raise ValueError('synthetic missing completion contract')\n",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment.update(
        {
            "PBS_JOBID": "TEST.123",
            "OLD_CHEMISTRY_TEST_MODE": "1",
            "OLD_CHEMISTRY_TEST_ROOT": str(root),
            "OLD_CHEMISTRY_TEST_REPO": str(repository),
            "OLD_CHEMISTRY_TEST_SCRIPT": str(fake_materializer),
            "OLD_CHEMISTRY_TEST_VALIDATOR_SCRIPT": str(fake_validator),
            "OLD_CHEMISTRY_TEST_PYTHON": str(fake_python),
            "OLD_CHEMISTRY_TEST_SAMPLE_INDEX": str(sample),
            "OLD_CHEMISTRY_TEST_ROW_META": str(row_meta),
            "OLD_CHEMISTRY_TEST_META_JSON": str(meta_json),
            "OLD_CHEMISTRY_TEST_RUN_BASE": str(run_base),
            "OLD_CHEMISTRY_TEST_STAMP": stamp,
        }
    )
    run_root = run_base / f"old_training_chemistry_{stamp}_TEST.123"
    return environment, run_root


class OldTrainingChemistryTests(unittest.TestCase):
    def build(
        self, source: pd.DataFrame | None = None, meta: pd.DataFrame | None = None
    ) -> dict[str, object]:
        default_source, default_meta = synthetic_frames()
        return build_old_training_chemistry(
            default_source if source is None else source,
            default_meta if meta is None else meta,
        )

    def test_positive_uses_active_canonical_structure(self) -> None:
        audit = self.build()["audit"]
        row = audit[audit["label"].eq(1)].iloc[0]
        self.assertEqual(row["original_active_smiles"], "C(C)O")
        self.assertEqual(row["canonical_modeled_smiles"], "CCO")
        self.assertEqual(row["structure_source_field"], "canonical_smiles")

    def test_negative_uses_decoy_not_parent(self) -> None:
        audit = self.build()["audit"]
        row = audit[audit["old_row_id"].eq(11)].iloc[0]
        self.assertEqual(row["canonical_modeled_smiles"], "CCN")
        self.assertEqual(row["parent_active_canonical_smiles"], "CCO")
        self.assertEqual(row["structure_source_field"], "decoy_smiles")

    def test_parent_canonical_cannot_become_negative_chemistry(self) -> None:
        source, meta = synthetic_frames()
        source.loc[1, "canonical_smiles"] = "c1ccccc1"
        meta.loc[1, "canonical_smiles"] = "c1ccccc1"
        row = self.build(source, meta)["audit"].query("old_row_id == 11").iloc[0]
        self.assertEqual(row["canonical_modeled_smiles"], "CCN")
        self.assertNotEqual(
            row["canonical_modeled_smiles"], row["parent_active_canonical_smiles"]
        )

    def test_missing_decoy_smiles_fails(self) -> None:
        source, meta = synthetic_frames()
        source.loc[1, "decoy_smiles"] = pd.NA
        meta.loc[1, "decoy_smiles"] = pd.NA
        with self.assertRaisesRegex(ValueError, "stable row IDs"):
            self.build(source, meta)

    def test_invalid_decoy_smiles_reports_stable_row(self) -> None:
        source, meta = synthetic_frames()
        source.loc[1, "decoy_smiles"] = "not-a-smiles"
        meta.loc[1, "decoy_smiles"] = "not-a-smiles"
        with self.assertRaisesRegex(ValueError, r"stable row IDs.*11"):
            self.build(source, meta)

    def test_conflicting_zinc_chemistry_fails(self) -> None:
        source, meta = synthetic_frames()
        source.loc[2, "decoy_smiles"] = "CCC"
        meta.loc[2, "decoy_smiles"] = "CCC"
        with self.assertRaisesRegex(ValueError, "conflicting canonical chemistry"):
            self.build(source, meta)

    def test_stable_row_ids_required_and_unique(self) -> None:
        source, meta = synthetic_frames()
        meta.loc[1, "_old_rebuild_row_offset"] = pd.NA
        with self.assertRaisesRegex(ValueError, "null or non-numeric"):
            self.build(source, meta)
        source, meta = synthetic_frames()
        meta.loc[1, "_old_rebuild_row_offset"] = 10
        with self.assertRaisesRegex(ValueError, "not unique"):
            self.build(source, meta)

    def test_persisted_indices_must_agree(self) -> None:
        source, meta = synthetic_frames()
        meta.loc[1, "_e1_original_row_index"] = 99
        with self.assertRaisesRegex(ValueError, "indices disagree"):
            self.build(source, meta)

    def test_key_audit_mismatch_fails(self) -> None:
        source, meta = synthetic_frames()
        source.loc[1, "zinc_id_keyaudit"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "key-audit mismatch"):
            self.build(source, meta)

    def test_gp_parent_zinc_assignments_are_unique(self) -> None:
        source, meta = synthetic_frames()
        duplicate_source = pd.concat([source, source.iloc[[1]]], ignore_index=True)
        duplicate_meta = pd.concat([meta, meta.iloc[[1]]], ignore_index=True)
        duplicate_meta.loc[len(duplicate_meta) - 1, "_old_rebuild_row_offset"] = 14
        duplicate_meta.loc[len(duplicate_meta) - 1, "_e1_original_row_index"] = 14
        with self.assertRaisesRegex(ValueError, "duplicate GP\\+parent\\+ZINC"):
            self.build(duplicate_source, duplicate_meta)

    def test_assignment_reuse_deduplicates_reference(self) -> None:
        tables = self.build()
        reference = tables["pmd_reference"]
        self.assertEqual(len(reference), 1)
        self.assertEqual(int(reference.iloc[0]["assignment_row_count"]), 3)
        self.assertEqual(int(reference.iloc[0]["distinct_zinc_id_count"]), 1)

    def test_cross_target_reuse_remains_in_provenance(self) -> None:
        tables = self.build()
        provenance = tables["provenance"]
        self.assertEqual(set(provenance["gp"]), {"GP1", "GP2"})
        reference = tables["pmd_reference"].iloc[0]
        self.assertEqual(int(reference["distinct_gp_count"]), 2)
        self.assertEqual(int(reference["cross_target_reuse_count"]), 1)

    def test_shuffled_inputs_are_deterministic(self) -> None:
        source, meta = synthetic_frames()
        first = self.build(source, meta)
        second = self.build(
            source.sample(frac=1, random_state=4).reset_index(drop=True),
            meta.sample(frac=1, random_state=9).reset_index(drop=True),
        )
        for key in (
            "audit",
            "active_reference",
            "pmd_reference",
            "provenance",
            "availability",
            "missing",
            "multiplicity_summary",
        ):
            pd.testing.assert_frame_equal(first[key], second[key])

    def test_symlink_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.parquet"
            target.write_bytes(b"test")
            link = root / "mutable.parquet"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                validate_input_path(link, "sample index")

    def test_nonempty_output_root_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "unrelated").write_text("keep")
            with self.assertRaisesRegex(ValueError, "existing output"):
                refuse_nonempty_output(root)
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(ValueError, "existing output"):
                refuse_nonempty_output(empty)

    def test_input_hash_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            path.write_bytes(b"content")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                validate_input_path(path, "sample index", "0" * 64)

    def test_count_reconciliation_fails_closed(self) -> None:
        source, meta = synthetic_frames()
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            build_old_training_chemistry(
                source, meta, expected_counts={"total_rows": 999}
            )

    def test_reference_id_is_deterministic(self) -> None:
        self.assertEqual(
            stable_reference_id("old_pmd", "CCN"),
            stable_reference_id("old_pmd", "CCN"),
        )
        self.assertNotEqual(
            stable_reference_id("old_pmd", "CCN"),
            stable_reference_id("old_active", "CCN"),
        )

    def test_equal_length_semantic_key_mismatch_fails(self) -> None:
        source, meta = synthetic_frames()
        meta.loc[1, "compound_chembl_id"] = "OTHER"
        meta.loc[1, "compound_chembl_id_keyaudit"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "semantic key mismatch"):
            self.build(source, meta)

    def test_non_ok_e1_status_fails(self) -> None:
        source, meta = synthetic_frames()
        meta.loc[2, "_e1_status"] = "FAILED"
        with self.assertRaisesRegex(ValueError, "must be OK"):
            self.build(source, meta)

    def test_invalid_meta_lineage_and_counts_leave_no_output_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, row_meta, meta_json = write_tiny_inputs(root)
            payload = json.loads(meta_json.read_text())
            payload["source_sample_index"] = str(root / "wrong.parquet")
            meta_json.write_text(json.dumps(payload))
            output = root / "lineage_output"
            with self.assertRaisesRegex(ValueError, "source_sample_index"):
                materialize(
                    sample,
                    row_meta,
                    meta_json,
                    output,
                    sha256(sample),
                    SYNTHETIC_COUNTS,
                )
            self.assertFalse(output.exists())

            sample, row_meta, meta_json = write_tiny_inputs(root)
            payload = json.loads(meta_json.read_text())
            payload["n_samples"] = 5
            meta_json.write_text(json.dumps(payload))
            output = root / "count_output"
            with self.assertRaisesRegex(ValueError, "n_samples mismatch"):
                materialize(
                    sample,
                    row_meta,
                    meta_json,
                    output,
                    sha256(sample),
                    SYNTHETIC_COUNTS,
                )
            self.assertFalse(output.exists())

            sample, row_meta, meta_json = write_tiny_inputs(root)
            payload = json.loads(meta_json.read_text())
            payload["label_counts"] = {"0": 2, "1": 2}
            meta_json.write_text(json.dumps(payload))
            output = root / "label_output"
            with self.assertRaisesRegex(ValueError, "label_counts mismatch"):
                materialize(
                    sample,
                    row_meta,
                    meta_json,
                    output,
                    sha256(sample),
                    SYNTHETIC_COUNTS,
                )
            self.assertFalse(output.exists())

    def test_post_parquet_scientific_failure_is_transactional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, meta = synthetic_frames()
            meta.loc[1, "compound_chembl_id"] = "OTHER"
            meta.loc[1, "compound_chembl_id_keyaudit"] = "OTHER"
            sample, row_meta, meta_json = write_tiny_inputs(root, source, meta)
            output = root / "scientific_failure"
            with self.assertRaisesRegex(ValueError, "semantic key mismatch"):
                materialize(
                    sample,
                    row_meta,
                    meta_json,
                    output,
                    sha256(sample),
                    SYNTHETIC_COUNTS,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(f".{output.name}.staging.*")), [])

    def test_serialization_failure_removes_staging_and_final_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, row_meta, meta_json = write_tiny_inputs(root)
            output = root / "serialization_failure"
            with mock.patch(
                "materialize_old_training_chemistry.atomic_write_tsv",
                side_effect=OSError("synthetic serialization failure"),
            ):
                with self.assertRaisesRegex(OSError, "serialization failure"):
                    materialize(
                        sample,
                        row_meta,
                        meta_json,
                        output,
                        sha256(sample),
                        SYNTHETIC_COUNTS,
                    )
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(f".{output.name}.staging.*")), [])

    def test_tiny_end_to_end_outputs_completion_and_empty_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, row_meta, meta_json = write_tiny_inputs(root)
            output = root / "output"
            materialize(
                sample,
                row_meta,
                meta_json,
                output,
                sha256(sample),
                SYNTHETIC_COUNTS,
            )
            self.assertEqual(
                set(REQUIRED_OUTPUT_FILES),
                {path.name for path in output.iterdir()},
            )
            missing = pd.read_csv(
                output / "old_training_missing_structures.tsv", sep="\t"
            )
            self.assertEqual(len(missing), 0)
            self.assertEqual(
                list(missing.columns),
                [
                    "old_row_id",
                    "gp",
                    "label",
                    "stable_compound_id",
                    "structure_source_field",
                    "original_structure",
                    "structure_input",
                    "failure_reason",
                ],
            )
            validate_completion_contract(output, SYNTHETIC_COUNTS)
            summary_mtime = (output / "run_summary.json").stat().st_mtime_ns
            self.assertGreaterEqual(
                summary_mtime,
                max(
                    path.stat().st_mtime_ns
                    for path in output.iterdir()
                    if path.name != "run_summary.json"
                ),
            )

    def test_completion_contract_rejects_missing_summary_and_wrong_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_OUTPUT_FILES:
                if name != "run_summary.json":
                    (root / name).write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run_summary.json"):
                validate_completion_contract(root, SYNTHETIC_COUNTS)
            wrong = {
                "status": "FAIL",
                "technical_status": "COMPLETE",
                "chemistry_status": "PASS",
                "counts": SYNTHETIC_COUNTS,
                "n_active_reference_compounds": 1,
                "n_pmd_reference_compounds": 1,
                "n_assignment_provenance_rows": 3,
            }
            (root / "run_summary.json").write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, "status mismatch"):
                validate_completion_contract(root, SYNTHETIC_COUNTS)
            wrong["status"] = "PASS"
            wrong["counts"] = {**SYNTHETIC_COUNTS, "total_rows": 99}
            (root / "run_summary.json").write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, "total_rows mismatch"):
                validate_completion_contract(root, SYNTHETIC_COUNTS)

    def test_shuffled_materializations_have_identical_scientific_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, meta = synthetic_frames()
            first_inputs = root / "first_inputs"
            second_inputs = root / "second_inputs"
            first_inputs.mkdir()
            second_inputs.mkdir()
            first = write_tiny_inputs(first_inputs, source, meta)
            second = write_tiny_inputs(
                second_inputs,
                source.sample(frac=1, random_state=4).reset_index(drop=True),
                meta.sample(frac=1, random_state=9).reset_index(drop=True),
            )
            outputs = []
            for index, inputs in enumerate((first, second)):
                output = root / f"output_{index}"
                materialize(
                    *inputs,
                    output,
                    sha256(inputs[0]),
                    SYNTHETIC_COUNTS,
                )
                outputs.append(output)
            scientific = (
                "old_training_chemistry_audit.tsv",
                "old_active_reference_compounds.tsv",
                "old_pmd_reference_compounds.tsv",
                "old_pmd_assignment_provenance.tsv",
                "old_training_gp_availability.tsv",
                "old_training_missing_structures.tsv",
                "old_pmd_multiplicity_summary.tsv",
                "resolved_old_chemistry_policy.json",
            )
            for name in scientific:
                self.assertEqual(
                    (outputs[0] / name).read_bytes(),
                    (outputs[1] / name).read_bytes(),
                    name,
                )
            first_summary = json.loads(
                (outputs[0] / "run_summary.json").read_text()
            )
            second_summary = json.loads(
                (outputs[1] / "run_summary.json").read_text()
            )
            first_summary.pop("output_hashes")
            second_summary.pop("output_hashes")
            self.assertEqual(first_summary, second_summary)

    def test_pbs_without_job_id_creates_no_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            environment = dict(os.environ)
            environment.pop("PBS_JOBID", None)
            result = subprocess.run(
                ["bash", str(PBS_PATH)],
                cwd=tmp,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertIn("must run inside a PBS allocation", result.stderr)

    def test_pbs_paths_are_physical_single_lines(self) -> None:
        lines = PBS_PATH.read_text(encoding="utf-8").splitlines()
        assignments = {
            line.split("=", 1)[0]: line
            for line in lines
            if line.startswith(("SAMPLE_INDEX=", "OLD_MEMMAP_ROOT="))
        }
        self.assertEqual(set(assignments), {"SAMPLE_INDEX", "OLD_MEMMAP_ROOT"})
        self.assertIn("formal_train_minus_active49_652364.full_sample_index.parquet", assignments["SAMPLE_INDEX"])
        self.assertTrue(assignments["OLD_MEMMAP_ROOT"].endswith("old652364_uint8_memmap"))

    def test_post_allocation_materializer_failure_preserves_exit_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake_materializer.py"
            fake.write_text("raise SystemExit(37)\n", encoding="utf-8")
            environment, run_root = pbs_test_environment(root, fake)
            result = subprocess.run(
                ["bash", str(PBS_PATH)],
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 37, result.stderr)
            status = json.loads((run_root / "wrapper_status.json").read_text())
            self.assertEqual(status["status"], "FAIL")
            self.assertEqual(status["exit_code"], 37)
            self.assertEqual(
                status["downstream_scientific_command_status"], "FAIL"
            )
            self.assertFalse(status["completion_validated"])
            self.assertNotIn('"status": "PASS"', (run_root / "wrapper_status.json").read_text())

    def test_pbs_test_mode_rejects_outside_and_symlinked_injections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp)
            for field, outside_name in (
                ("OLD_CHEMISTRY_TEST_VALIDATOR_SCRIPT", "outside_validator.py"),
                ("OLD_CHEMISTRY_TEST_PYTHON", "outside_python"),
            ):
                root = container / field.lower()
                root.mkdir()
                fake = root / "fake_materializer.py"
                fake.write_text("raise SystemExit(37)\n", encoding="utf-8")
                environment, run_root = pbs_test_environment(root, fake)
                outside = container / outside_name
                outside.write_text(
                    "#!/bin/bash\nexit 0\n"
                    if field.endswith("PYTHON")
                    else "def validate_completion_contract(path): pass\n",
                    encoding="utf-8",
                )
                outside.chmod(0o755)
                environment[field] = str(outside)
                result = subprocess.run(
                    ["bash", str(PBS_PATH)],
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(run_root.exists())
                self.assertIn("escapes test root", result.stderr)

            root = container / "symlink_case"
            root.mkdir()
            fake = root / "fake_materializer.py"
            fake.write_text("raise SystemExit(37)\n", encoding="utf-8")
            environment, run_root = pbs_test_environment(root, fake)
            link = root / "linked_python"
            link.symlink_to(sys.executable)
            environment["OLD_CHEMISTRY_TEST_PYTHON"] = str(link)
            result = subprocess.run(
                ["bash", str(PBS_PATH)],
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(run_root.exists())
            self.assertIn("missing or a symlink", result.stderr)

    def test_completion_failure_cannot_become_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake_materializer.py"
            fake.write_text("raise SystemExit(0)\n", encoding="utf-8")
            environment, run_root = pbs_test_environment(root, fake)
            result = subprocess.run(
                ["bash", str(PBS_PATH)],
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            status = json.loads((run_root / "wrapper_status.json").read_text())
            self.assertEqual(status["status"], "FAIL")
            self.assertEqual(status["failing_stage"], "completion_validation")
            self.assertEqual(
                status["downstream_scientific_command_status"], "PASS"
            )
            self.assertFalse(status["completion_validated"])

    def test_run_root_collision_preserves_existing_contents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake_materializer.py"
            fake.write_text("raise SystemExit(99)\n", encoding="utf-8")
            environment, run_root = pbs_test_environment(root, fake)
            run_root.mkdir()
            sentinel = run_root / "immutable.txt"
            sentinel.write_bytes(b"do-not-change")
            before = sha256(sentinel)
            result = subprocess.run(
                ["bash", str(PBS_PATH)],
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sha256(sentinel), before)
            self.assertEqual({path.name for path in run_root.iterdir()}, {"immutable.txt"})

    def test_submission_wrapper_invokes_fake_qsub_once_without_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            counter = root / "qsub_count.txt"
            arguments = root / "qsub_args.json"
            fake_qsub = fake_bin / "qsub"
            fake_qsub.write_text(
                "#!/bin/bash\n"
                "set -eu\n"
                f"count=0; [[ ! -f {counter!s} ]] || count=$(cat {counter!s})\n"
                f"printf '%s\\n' $((count + 1)) > {counter!s}\n"
                f"python3 -c 'import json,sys; open(sys.argv[1],\"w\").write(json.dumps(sys.argv[2:]))' {arguments!s} \"$@\"\n"
                "printf '999.test\\n'\n",
                encoding="utf-8",
            )
            fake_qsub.chmod(0o755)
            environment = dict(os.environ)
            environment.update(
                {
                    "OLD_CHEMISTRY_TEST_MODE": "1",
                    "OLD_CHEMISTRY_TEST_ROOT": str(root),
                    "PATH": f"{fake_bin}:{environment['PATH']}",
                }
            )
            result = subprocess.run(
                ["bash", str(SUBMIT_PATH)],
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(counter.read_text().strip(), "1")
            args = json.loads(arguments.read_text())
            self.assertEqual(args.count("-o"), 1)
            self.assertEqual(args.count("-e"), 1)
            self.assertNotIn("-q", args)
            stdout_path = Path(args[args.index("-o") + 1])
            stderr_path = Path(args[args.index("-e") + 1])
            self.assertTrue(stdout_path.is_relative_to(root))
            self.assertTrue(stderr_path.is_relative_to(root))
            self.assertIn("job_id=999.test", result.stdout)

    def test_production_render_only_uses_ephemeral_and_never_invokes_qsub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            counter = root / "qsub_was_called"
            fake_qsub = fake_bin / "qsub"
            fake_qsub.write_text(
                f"#!/bin/bash\nprintf called > {counter!s}\n",
                encoding="utf-8",
            )
            fake_qsub.chmod(0o755)
            before = sorted(
                (path.relative_to(root), path.read_bytes() if path.is_file() else None)
                for path in root.rglob("*")
            )
            environment = dict(os.environ)
            environment.pop("OLD_CHEMISTRY_TEST_MODE", None)
            environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
            result = subprocess.run(
                ["bash", str(SUBMIT_PATH), "--render-only"],
                cwd=root,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(counter.exists())
            command_line = next(
                line for line in result.stdout.splitlines()
                if line.startswith("qsub_command=")
            )
            args = shlex.split(command_line.split("=", 1)[1])
            self.assertEqual(args[0], "qsub")
            self.assertNotIn("-q", args)
            ephemeral_root = Path(
                "/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet"
            )
            home_root = Path("/rds/general/user/mm3222/home")
            repository = Path("/rds/general/user/mm3222/home/AtomNet")
            for option in ("-o", "-e"):
                path = Path(args[args.index(option) + 1])
                self.assertTrue(path.is_relative_to(ephemeral_root))
                self.assertFalse(path.is_relative_to(home_root))
                self.assertFalse(path.is_relative_to(repository))
            after = sorted(
                (path.relative_to(root), path.read_bytes() if path.is_file() else None)
                for path in root.rglob("*")
            )
            self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
