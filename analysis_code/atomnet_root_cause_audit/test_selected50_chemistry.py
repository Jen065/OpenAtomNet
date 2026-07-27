#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from atomnet_root_cause_audit import (
    Log,
    SELECTED50_ID_COLUMN,
    apply_selected50_structure_recovery,
    approximate_nn,
    attach_chem_cache,
    canonicalize_unique,
    load_test_manifest,
    main,
    materialize_selected50_accepted_recovery,
    scaffold_coverage,
    selected50_chemistry_tables,
    sha256_file,
)

READY_SOURCE = str(
    (
        Path(__file__).resolve().parents[2]
        / "docking/reports/dockable_decoys_manifest_selected30_READY_v2_checkpoint.tsv"
    ).resolve()
)
MATERIALIZER = Path(__file__).with_name(
    "materialize_selected50_accepted_recovery.py"
).resolve()


def manifest_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "selected50_row_idx": 10,
                "gp": "GP1",
                "label": 1,
                "smiles": "C(C)O",
                "canonical_smiles": "CCO",
                "zinc_id": "",
                "decoy_smiles": "",
                "compound_chembl_id": "ACT1",
                "pair_stem": "ACT1",
                "ligand_clean_path": "/pose/a",
                "dock_raw_path": "/raw/a",
                "source": "active_source",
                "selected50_resolution_method": "synthetic",
            },
            {
                "selected50_row_idx": 11,
                "gp": "GP1",
                "label": 0,
                "smiles": "",
                "canonical_smiles": "PARENT1",
                "zinc_id": "Z1",
                "decoy_smiles": "C(C)N",
                "compound_chembl_id": "ACT1",
                "pair_stem": "ACT1__Z1",
                "ligand_clean_path": "/pose/d1",
                "dock_raw_path": "/raw/d1",
                "source": "pmd",
                "selected50_resolution_method": "synthetic",
            },
            {
                "selected50_row_idx": 12,
                "gp": "GP1",
                "label": 0,
                "smiles": "",
                "canonical_smiles": "PARENT2",
                "zinc_id": "Z1",
                "decoy_smiles": "CCN",
                "compound_chembl_id": "ACT2",
                "pair_stem": "ACT2__Z1",
                "ligand_clean_path": "/pose/d2",
                "dock_raw_path": "/raw/d2",
                "source": "pmd",
                "selected50_resolution_method": "synthetic",
            },
            {
                "selected50_row_idx": 13,
                "gp": "GP2",
                "label": 0,
                "smiles": "",
                "canonical_smiles": "PARENT3",
                "zinc_id": "Z1",
                "decoy_smiles": "CCN",
                "compound_chembl_id": "ACT3",
                "pair_stem": "ACT3__Z1",
                "ligand_clean_path": "/pose/d3",
                "dock_raw_path": "/raw/d3",
                "source": "pmd",
                "selected50_resolution_method": "synthetic",
            },
            {
                "selected50_row_idx": 14,
                "gp": "GP2",
                "label": 0,
                "smiles": "",
                "canonical_smiles": "PARENT4",
                "zinc_id": "Z2",
                "decoy_smiles": "",
                "compound_chembl_id": "ACT4",
                "pair_stem": "ACT4__Z2",
                "ligand_clean_path": "/pose/d4",
                "dock_raw_path": "/raw/d4",
                "source": "pmd",
                "selected50_resolution_method": "synthetic",
            },
        ]
    )


class Selected50ChemistryTests(unittest.TestCase):
    def load(self, rows: pd.DataFrame | None = None) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (rows if rows is not None else manifest_rows()).to_csv(
                root / "selected50_manifest.tsv", sep="\t", index=False
            )
            frame, _ = load_test_manifest(root, Log(root / "test.log"))
            cache = canonicalize_unique(frame["raw_smiles"], 1, Log(root / "chem.log"))
            return attach_chem_cache(frame, cache)

    def test_negative_uses_decoy_not_parent_and_fields_do_not_mix(self) -> None:
        frame = self.load()
        neg = frame.loc[frame["row_i"].eq(11)].iloc[0]
        pos = frame.loc[frame["row_i"].eq(10)].iloc[0]
        self.assertEqual(neg["raw_smiles"], "C(C)N")
        self.assertEqual(neg["canonical_smiles"], "CCN")
        self.assertEqual(neg["parent_canonical_smiles"], "PARENT1")
        self.assertEqual(neg["structure_source_field"], "decoy_smiles")
        self.assertEqual(pos["raw_smiles"], "CCO")
        self.assertEqual(pos["original_active_smiles"], "C(C)O")
        self.assertEqual(pos["structure_source_field"], "canonical_smiles")

    def test_missing_decoy_never_falls_back(self) -> None:
        frame = self.load()
        row = frame.loc[frame["row_i"].eq(14)].iloc[0]
        self.assertTrue(pd.isna(row["canonical_smiles"]))
        self.assertEqual(
            row["structure_missing_reason"],
            "missing_decoy_smiles_no_parent_fallback",
        )

    def test_stable_id_required_and_duplicate_safe(self) -> None:
        missing = manifest_rows().drop(columns=["selected50_row_idx"])
        with self.assertRaises(KeyError):
            self.load(missing)
        duplicate = manifest_rows()
        duplicate.loc[1, "selected50_row_idx"] = 10
        with self.assertRaises(ValueError):
            self.load(duplicate)

    def test_gp_dedup_cross_parent_and_cross_gp(self) -> None:
        frame = self.load()
        audit, _, _ = selected50_chemistry_tables(frame, ["GP1", "GP2"])
        z1 = audit[audit["zinc_id"].astype(str).eq("Z1")]
        gp1 = z1[z1["target"].eq("GP1")]
        self.assertEqual(gp1["selected_row_multiplicity"].dropna().unique().tolist(), [2])
        self.assertEqual(gp1["distinct_parent_count"].dropna().unique().tolist(), [2])
        self.assertEqual(z1["cross_target_count"].dropna().unique().tolist(), [2])
        units = z1[["target", "canonical_modeled_smiles"]].drop_duplicates()
        self.assertEqual(len(units), 2)

    def test_raw_and_exact_excluded_nn_differ(self) -> None:
        ref = pd.DataFrame(
            {
                "target": ["TRAIN", "TRAIN"],
                "canonical_smiles": ["CCN", "CCCC"],
            }
        )
        query = pd.DataFrame(
            {"target": ["GP1"], "canonical_smiles": ["CCN"]}
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Log(Path(tmp) / "nn.log")
            raw, _ = approximate_nn(ref, query, 1, 7, 1, log, False)
            novel, _ = approximate_nn(ref, query, 1, 7, 1, log, True)
        self.assertEqual(raw.loc[0, "nn_similarity_1"], 1.0)
        self.assertLess(novel.loc[0, "nn_similarity_1"], 1.0)
        self.assertNotEqual(
            raw.loc[0, "coverage_family"], novel.loc[0, "coverage_family"]
        )

    def test_acyclic_has_no_shared_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = canonicalize_unique(["CCN", "CCC"], 1, Log(Path(tmp) / "c.log"))
        self.assertTrue(cache["murcko_scaffold"].isna().all())
        query = pd.DataFrame(
            {"target": ["GP1"], "canonical_smiles": ["CCN"], "murcko_scaffold": [None]}
        )
        ref = pd.DataFrame(
            {"target": ["TRAIN"], "canonical_smiles": ["CCC"], "murcko_scaffold": [None]}
        )
        out = scaffold_coverage(query, ref, "test")
        self.assertEqual(out.loc[0, "n_query_acyclic_rows"], 1)
        self.assertTrue(pd.isna(out.loc[0, "row_scaffold_overlap_fraction"]))

    def test_missing_or_extra_gp_fails_explicitly(self) -> None:
        frame = self.load()
        with self.assertRaisesRegex(ValueError, "GP set mismatch"):
            selected50_chemistry_tables(frame, ["GP1"])
        with self.assertRaisesRegex(ValueError, "GP set mismatch"):
            selected50_chemistry_tables(frame, ["GP1", "GP2", "GP3"])

    def test_shuffled_manifest_is_invariant(self) -> None:
        first = self.load()
        second = self.load(manifest_rows().sample(frac=1, random_state=19))
        a1, m1, g1 = selected50_chemistry_tables(first, ["GP1", "GP2"])
        a2, m2, g2 = selected50_chemistry_tables(second, ["GP1", "GP2"])
        cols = [
            "selected50_row_idx",
            "canonical_modeled_smiles",
            "selected_row_multiplicity",
            "distinct_parent_count",
            "distinct_path_count",
            "cross_target_count",
        ]
        pd.testing.assert_frame_equal(
            a1[cols].sort_values("selected50_row_idx").reset_index(drop=True),
            a2[cols].sort_values("selected50_row_idx").reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            m1.sort_values("selected50_row_idx").reset_index(drop=True),
            m2.sort_values("selected50_row_idx").reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(g1, g2)


class HistoricalSelected50RecoveryTests(unittest.TestCase):
    def build_fixture(self, root: Path) -> tuple[pd.DataFrame, Path]:
        gps = ["PCK1"] + [f"GP{i:02d}" for i in range(1, 50)]
        rows: list[dict[str, object]] = []
        positive_ids: list[int] = []
        for i in range(16):
            row_id = 1000 + i
            positive_ids.append(row_id)
            rows.append(
                {
                    "selected50_row_idx": row_id,
                    "gp": "PCK1",
                    "label": 1,
                    "smiles": "",
                    "canonical_smiles": "",
                    "zinc_id": "",
                    "decoy_smiles": "",
                    "compound_chembl_id": f"CHEMBL_PCK1_{i:02d}",
                    "pair_stem": f"CHEMBL_PCK1_{i:02d}",
                    "source": "pck1",
                    "selected50_resolution_method": "synthetic",
                }
            )
        for i, gp in enumerate(gps[1:], 1):
            rows.append(
                {
                    "selected50_row_idx": 2000 + i,
                    "gp": gp,
                    "label": 1,
                    "smiles": "CCO",
                    "canonical_smiles": "CCO",
                    "zinc_id": "",
                    "decoy_smiles": "",
                    "compound_chembl_id": f"ACTIVE_{gp}",
                    "pair_stem": f"ACTIVE_{gp}",
                    "source": "direct",
                    "selected50_resolution_method": "synthetic",
                }
            )
        negative_ids: list[int] = []
        for i in range(202):
            gp = gps[i % len(gps)]
            row_id = 3000 + i
            negative_ids.append(row_id)
            rows.append(
                {
                    "selected50_row_idx": row_id,
                    "gp": gp,
                    "label": 0,
                    "smiles": "",
                    "canonical_smiles": f"PARENT_{i}",
                    "zinc_id": f"Z{i:03d}",
                    "decoy_smiles": "",
                    "compound_chembl_id": f"PARENT_{i:03d}",
                    "pair_stem": f"PARENT_{i:03d}__Z{i:03d}",
                    "source": "pmd",
                    "selected50_resolution_method": "synthetic",
                }
            )
        manifest = pd.DataFrame(rows)
        manifest_root = root / "manifest"
        manifest_root.mkdir()
        manifest.to_csv(
            manifest_root / "selected50_manifest.tsv", sep="\t", index=False
        )
        frame, _ = load_test_manifest(manifest_root, Log(root / "load.log"))

        positive_candidates = []
        for i, row_id in enumerate(positive_ids):
            recovered = i < 7
            positive_candidates.append(
                {
                    "selected50_row_idx": row_id,
                    "gp": "PCK1",
                    "compound_chembl_id": f"CHEMBL_PCK1_{i:02d}",
                    "matched_path": "/historical/active.tsv" if recovered else "",
                    "matched_source_row": i if recovered else "",
                    "raw_smiles": "C(C)O" if recovered else "",
                    "canonicalized_smiles": "CCO" if recovered else "",
                    "parse_status": "PASS" if recovered else "NO_MATCH",
                    "structure_field": "canonical_smiles" if recovered else "",
                    "proposed_resolution_status": (
                        "RECOVERED" if recovered else "UNRESOLVED"
                    ),
                    "conflict_status": "NONE",
                }
            )
        negative_candidates = []
        for i, row_id in enumerate(negative_ids):
            negative_candidates.append(
                {
                    "selected50_row_idx": row_id,
                    "gp": gps[i % len(gps)],
                    "compound_chembl_id": f"PARENT_{i:03d}",
                    "zinc_id": f"Z{i:03d}",
                    "matched_path": READY_SOURCE,
                    "matched_source_row": i,
                    "decoy_smiles": "C(C)N",
                    "canonicalized_decoy_smiles": "CCN",
                    "parse_status": "PASS",
                    "structure_field": "fourth_headerless_field_declared_smiles",
                    "exact_pair_match": True,
                    "proposed_resolution_status": "RECOVERED",
                    "conflict_status": "NONE",
                }
            )
        nonaccepted = dict(negative_candidates[0])
        nonaccepted["matched_path"] = "/historical/recognized_nonaccepted.tsv"
        nonaccepted["matched_source_row"] = 99999
        nonaccepted["exact_pair_match"] = False
        negative_candidates.append(nonaccepted)
        candidates = root / "candidates"
        candidates.mkdir()
        pd.DataFrame(positive_candidates).to_csv(
            candidates / "positive_recovery_candidates.tsv", sep="\t", index=False
        )
        pd.DataFrame(negative_candidates).to_csv(
            candidates / "negative_recovery_candidates.tsv", sep="\t", index=False
        )
        (candidates / "search_summary.json").write_text(
            """{
  "results": {
    "positives_recovered": 7,
    "positives_unresolved": 9,
    "positives_conflicting": 0,
    "negatives_recovered": 202,
    "negatives_unresolved": 0,
    "negatives_conflicting": 0
  }
}
"""
        )
        audit = root / "audit"
        materialize_selected50_accepted_recovery(
            manifest_root / "selected50_manifest.tsv",
            candidates,
            audit,
            MATERIALIZER,
        )
        return frame, audit

    @staticmethod
    def expected_counts() -> dict[str, int]:
        return {
            "positive_eligible": 56,
            "positive_unresolved_total": 9,
            "negative_eligible": 202,
            "negative_unresolved_total": 0,
            "total_eligible": 258,
            "total_unresolved": 9,
            "total_rows": 267,
        }

    def recover(
        self, frame: pd.DataFrame, audit: Path
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        return apply_selected50_structure_recovery(
            frame,
            audit,
            manifest_path=audit.parent / "manifest/selected50_manifest.tsv",
            expected_reconciliation=self.expected_counts(),
        )

    def chemistry_tables(
        self, frame: pd.DataFrame, root: Path
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        cache = canonicalize_unique(
            frame["raw_smiles"], 1, Log(root / "canonicalize.log")
        )
        attached = attach_chem_cache(frame, cache)
        return selected50_chemistry_tables(
            attached, ["PCK1"] + [f"GP{i:02d}" for i in range(1, 50)]
        )

    @staticmethod
    def refresh_output_hash(audit: Path, name: str) -> None:
        path = audit / "input_hashes.json"
        hashes = json.loads(path.read_text())
        hashes["accepted_outputs"][name] = sha256_file(audit / name)
        path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")

    @staticmethod
    def materialize_again(root: Path, audit: Path, name: str) -> Path:
        output = root / name
        materialize_selected50_accepted_recovery(
            root / "manifest/selected50_manifest.tsv",
            root / "candidates",
            output,
            MATERIALIZER,
        )
        return output

    def test_seven_pck1_recovered_nine_unresolved_and_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            recovered, counts = self.recover(frame, audit)
            pck1 = recovered[recovered["target"].eq("PCK1")]
            self.assertEqual(
                pck1["resolution_method"].eq("historical_exact_compound_id").sum(),
                7,
            )
            self.assertEqual(pck1["resolution_method"].eq("unresolved").sum(), 9)
            self.assertEqual(counts["positive_eligible"], 56)
            self.assertEqual(counts["negative_eligible"], 202)
            self.assertEqual(counts["total_eligible"], 258)
            self.assertEqual(counts["total_unresolved"], 9)

    def test_202_exact_negative_recoveries_and_all_negative_gps_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            recovered, _ = self.recover(frame, audit)
            negatives = recovered[recovered["label"].eq(0)]
            self.assertEqual(
                negatives["resolution_method"].eq(
                    "historical_exact_gp_parent_zinc"
                ).sum(),
                202,
            )
            self.assertTrue(negatives["recovery_source_path"].eq(READY_SOURCE).all())
            _, missing, availability = self.chemistry_tables(recovered, root)
            self.assertEqual(len(missing), 9)
            self.assertEqual(availability["negative_status"].eq("PASS").sum(), 50)
            self.assertEqual(availability["positive_status"].eq("PASS").sum(), 49)
            pck1 = availability[availability["gp"].eq("PCK1")].iloc[0]
            self.assertEqual(pck1["positive_status"], "PARTIAL")
            self.assertEqual(pck1["n_valid_positive_structures"], 7)
            self.assertEqual(pck1["n_positive_rows"], 16)

    def test_negative_recovery_requires_exact_gp_parent_and_zinc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            candidates = pd.read_csv(
                root / "candidates/negative_recovery_candidates.tsv", sep="\t"
            )
            candidates.loc[0, "gp"] = "WRONG_GP"
            candidates.to_csv(
                root / "candidates/negative_recovery_candidates.tsv",
                sep="\t",
                index=False,
            )
            with self.assertRaisesRegex(ValueError, "Missing accepted negative queries"):
                self.materialize_again(root, audit, "bad")

    def test_conflicting_historical_recovery_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            candidates = pd.read_csv(
                root / "candidates/positive_recovery_candidates.tsv", sep="\t"
            )
            candidates.loc[0, "conflict_status"] = "CONFLICT"
            candidates.to_csv(
                root / "candidates/positive_recovery_candidates.tsv",
                sep="\t",
                index=False,
            )
            with self.assertRaisesRegex(ValueError, "Inconsistent recovered"):
                self.materialize_again(root, audit, "bad")

    def test_candidate_inventory_retains_recognized_nonaccepted_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, audit = self.build_fixture(root)
            candidates = pd.read_csv(
                root / "candidates/negative_recovery_candidates.tsv", sep="\t"
            )
            provenance = pd.read_csv(
                audit / "negative_recovery_accepted_provenance.tsv", sep="\t"
            )
            self.assertEqual(len(candidates), 203)
            self.assertEqual(len(provenance), 202)
            self.assertNotIn(
                "/historical/recognized_nonaccepted.tsv",
                set(provenance["matched_path"]),
            )
            summary = json.loads(
                (audit / "accepted_recovery_summary.json").read_text()
            )
            self.assertEqual(summary["negative_nonaccepted_candidate_count"], 1)
            reasons = summary["negative_candidate_selection_reasons"]
            self.assertEqual(reasons["accepted_ready_v2_exact_pair"], 202)
            self.assertEqual(reasons["non_approved_source_non_exact_pair"], 1)
            self.assertEqual(reasons["other_or_unclassified"], 0)
            self.assertEqual(reasons["total"], len(candidates))
            self.assertEqual(
                sum(value for key, value in reasons.items() if key != "total"),
                len(candidates),
            )

    def test_accepted_query_extra_missing_and_duplicate_fail(self) -> None:
        for mutation, message in (
            ("extra", "query-set mismatch"),
            ("missing", "query-set mismatch"),
            ("duplicate", "Duplicate positive accepted query"),
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                frame, audit = self.build_fixture(root)
                path = audit / "positive_recovery_accepted.tsv"
                accepted = pd.read_csv(path, sep="\t")
                if mutation == "extra":
                    row = accepted.iloc[0].copy()
                    row["selected50_row_idx"] = 999999
                    row["compound_chembl_id"] = "FABRICATED"
                    accepted = pd.concat([accepted, row.to_frame().T], ignore_index=True)
                elif mutation == "missing":
                    accepted = accepted.iloc[1:].copy()
                else:
                    accepted = pd.concat(
                        [accepted, accepted.iloc[[0]]], ignore_index=True
                    )
                accepted.to_csv(path, sep="\t", index=False)
                self.refresh_output_hash(audit, path.name)
                with self.assertRaisesRegex(ValueError, message):
                    self.recover(frame, audit)

    def test_duplicate_accepted_provenance_identity_fails(self) -> None:
        for name, message in (
            (
                "positive_recovery_accepted_provenance.tsv",
                "Duplicate positive accepted provenance identity",
            ),
            (
                "negative_recovery_accepted_provenance.tsv",
                "Duplicate negative accepted provenance identity",
            ),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                frame, audit = self.build_fixture(root)
                path = audit / name
                provenance = pd.read_csv(path, sep="\t")
                provenance = pd.concat(
                    [provenance, provenance.iloc[[0]]], ignore_index=True
                )
                provenance.to_csv(path, sep="\t", index=False)
                self.refresh_output_hash(audit, name)
                with self.assertRaisesRegex(ValueError, message):
                    self.recover(frame, audit)

    def test_forged_distinct_declared_identity_does_not_hide_semantic_duplicate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            path = audit / "positive_recovery_accepted_provenance.tsv"
            provenance = pd.read_csv(path, sep="\t")
            duplicate = provenance.iloc[0].copy()
            duplicate["evidence_identity"] = '["fabricated","identity"]'
            provenance = pd.concat(
                [provenance, duplicate.to_frame().T], ignore_index=True
            )
            provenance.to_csv(path, sep="\t", index=False)
            self.refresh_output_hash(audit, path.name)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.recover(frame, audit)

    def test_declared_recomputed_identity_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            path = audit / "negative_recovery_accepted_provenance.tsv"
            provenance = pd.read_csv(path, sep="\t")
            provenance.loc[0, "evidence_identity"] = '["wrong"]'
            provenance.to_csv(path, sep="\t", index=False)
            self.refresh_output_hash(audit, path.name)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.recover(frame, audit)

    def test_negative_accepted_query_extra_missing_and_duplicate_fail(self) -> None:
        for mutation, message in (
            ("extra", "query-set mismatch"),
            ("missing", "query-set mismatch"),
            ("duplicate", "Duplicate negative accepted query"),
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                frame, audit = self.build_fixture(root)
                path = audit / "negative_recovery_accepted.tsv"
                accepted = pd.read_csv(path, sep="\t")
                if mutation == "extra":
                    row = accepted.iloc[0].copy()
                    row["selected50_row_idx"] = 999999
                    row["zinc_id"] = "FABRICATED"
                    accepted = pd.concat(
                        [accepted, row.to_frame().T], ignore_index=True
                    )
                elif mutation == "missing":
                    accepted = accepted.iloc[1:].copy()
                else:
                    accepted = pd.concat(
                        [accepted, accepted.iloc[[0]]], ignore_index=True
                    )
                accepted.to_csv(path, sep="\t", index=False)
                self.refresh_output_hash(audit, path.name)
                with self.assertRaisesRegex(ValueError, message):
                    self.recover(frame, audit)

    def test_materializer_refuses_unrelated_nonempty_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, audit = self.build_fixture(root)
            output = root / "nonempty"
            output.mkdir()
            marker = output / "unrelated.txt"
            marker.write_text("preserve\n")
            with self.assertRaisesRegex(FileExistsError, "nonempty"):
                materialize_selected50_accepted_recovery(
                    root / "manifest/selected50_manifest.tsv",
                    root / "candidates",
                    output,
                    MATERIALIZER,
                )
            self.assertEqual(marker.read_text(), "preserve\n")

    def test_unclassified_negative_candidate_fails_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, audit = self.build_fixture(root)
            path = root / "candidates/negative_recovery_candidates.tsv"
            candidates = pd.read_csv(path, sep="\t")
            candidates["exact_pair_match"] = candidates[
                "exact_pair_match"
            ].astype("string")
            candidates.loc[0, "exact_pair_match"] = "MAYBE"
            candidates.to_csv(path, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "unclassified"):
                self.materialize_again(root, audit, "unclassified")

    def test_distinct_corroborating_positive_evidence_controls_multiplicity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            candidates = pd.read_csv(
                root / "candidates/positive_recovery_candidates.tsv", sep="\t"
            )
            corroborating = candidates[candidates["proposed_resolution_status"].eq(
                "RECOVERED"
            )].iloc[0].copy()
            corroborating["matched_path"] = "/historical/corroborating.tsv"
            corroborating["matched_source_row"] = 9001
            candidates = pd.concat(
                [candidates, corroborating.to_frame().T], ignore_index=True
            )
            candidates.to_csv(
                root / "candidates/positive_recovery_candidates.tsv",
                sep="\t",
                index=False,
            )
            accepted_dir = self.materialize_again(root, audit, "corroborating")
            recovered, _ = apply_selected50_structure_recovery(
                frame,
                accepted_dir,
                manifest_path=root / "manifest/selected50_manifest.tsv",
                expected_reconciliation=self.expected_counts(),
            )
            row = recovered[
                recovered[SELECTED50_ID_COLUMN].astype(str).eq(
                    str(corroborating[SELECTED50_ID_COLUMN])
                )
            ].iloc[0]
            self.assertEqual(int(row["reference_multiplicity"]), 2)
            self.assertEqual(int(row["canonical_agreement_count"]), 2)

    def test_conflicting_corroborating_chemistry_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, audit = self.build_fixture(root)
            candidates = pd.read_csv(
                root / "candidates/positive_recovery_candidates.tsv", sep="\t"
            )
            conflicting = candidates[candidates["proposed_resolution_status"].eq(
                "RECOVERED"
            )].iloc[0].copy()
            conflicting["matched_path"] = "/historical/conflicting.tsv"
            conflicting["matched_source_row"] = 9002
            conflicting["raw_smiles"] = "CCC"
            conflicting["canonicalized_smiles"] = "CCC"
            candidates = pd.concat(
                [candidates, conflicting.to_frame().T], ignore_index=True
            )
            candidates.to_csv(
                root / "candidates/positive_recovery_candidates.tsv",
                sep="\t",
                index=False,
            )
            with self.assertRaisesRegex(ValueError, "identity conflict"):
                self.materialize_again(root, audit, "conflicting")

    def test_candidate_hash_change_after_materialization_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            path = root / "candidates/negative_recovery_candidates.tsv"
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "candidate inventory hash mismatch"):
                self.recover(frame, audit)

    def test_missing_expected_candidate_query_fails_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, audit = self.build_fixture(root)
            for name, message in (
                ("positive_recovery_candidates.tsv", "Missing positive candidate queries"),
                ("negative_recovery_candidates.tsv", "Missing accepted negative queries"),
            ):
                with self.subTest(name=name):
                    path = root / "candidates" / name
                    original = pd.read_csv(path, sep="\t")
                    stable_id = original.iloc[0][SELECTED50_ID_COLUMN]
                    reduced = original[
                        original[SELECTED50_ID_COLUMN].ne(stable_id)
                    ]
                    reduced.to_csv(path, sep="\t", index=False)
                    with self.assertRaisesRegex(ValueError, message):
                        self.materialize_again(root, audit, f"missing_{name}")
                    original.to_csv(path, sep="\t", index=False)

    def test_production_loader_does_not_parse_candidate_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            original_read_csv = pd.read_csv

            def guarded_read_csv(path, *args, **kwargs):
                if str(path).endswith("_recovery_candidates.tsv"):
                    raise AssertionError("production parsed candidate inventory")
                return original_read_csv(path, *args, **kwargs)

            with patch(
                "atomnet_root_cause_audit.pd.read_csv", side_effect=guarded_read_csv
            ):
                self.recover(frame, audit)

    def test_shuffled_recovery_tables_are_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, audit = self.build_fixture(root)
            first_tables = {
                name: (audit / name).read_bytes()
                for name in (
                    "positive_recovery_accepted.tsv",
                    "negative_recovery_accepted.tsv",
                )
            }
            for name in (
                "positive_recovery_candidates.tsv",
                "negative_recovery_candidates.tsv",
            ):
                path = root / "candidates" / name
                shuffled = pd.read_csv(path, sep="\t").sample(
                    frac=1, random_state=31
                )
                shuffled.to_csv(path, sep="\t", index=False)
            shuffled_dir = self.materialize_again(root, audit, "shuffled")
            for name, expected in first_tables.items():
                self.assertEqual((shuffled_dir / name).read_bytes(), expected)


class ChemistryOnlyCliTests(unittest.TestCase):
    @staticmethod
    def phase(status: str) -> dict[str, object]:
        preflight = {
            "scientific_status": status,
            "technical_status": "CHEMISTRY_PHASE_COMPLETE",
            "allow_partial_chemistry": False,
            "stop_after_chemistry": True,
            "partial_override_used": False,
            "downstream_started": False,
        }
        return {
            "scientific_status": status,
            "preflight": preflight,
            "test": pd.DataFrame(),
            "manifest_path": Path("/manifest"),
            "historical_dir": Path("/history"),
            "test_counts": {},
            "reconciliation": {},
            "missing_structures": pd.DataFrame(),
            "gp_availability": pd.DataFrame(),
        }

    @staticmethod
    def phase_runner(status: str):
        phase = ChemistryOnlyCliTests.phase(status)

        def run(args, out: Path, log):
            (out / "resolved_chemistry_config.json").write_text(
                json.dumps(
                    {
                        "allow_partial_chemistry": bool(
                            args.allow_partial_chemistry
                        ),
                        "stop_after_chemistry": bool(args.stop_after_chemistry),
                        "partial_override_used": False,
                    }
                )
            )
            return phase

        return run

    @staticmethod
    def cli(out: Path, *extra: str) -> list[str]:
        return [
            "--test-dir",
            "/frozen",
            "--historical-chemistry-audit-dir",
            "/history",
            "--out",
            str(out),
            *extra,
        ]

    def test_partial_without_allow_exits_three_without_downstream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase",
                side_effect=self.phase_runner("PARTIAL"),
            ), patch("atomnet_root_cause_audit.dataset_paths") as downstream, patch(
                "atomnet_root_cause_audit.memmap_1d"
            ) as memmap_loader:
                code = main(self.cli(out, "--stop-after-chemistry"))
            self.assertEqual(code, 3)
            downstream.assert_not_called()
            memmap_loader.assert_not_called()
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            status = json.loads((out / "RUN_STATUS.json").read_text())
            self.assertEqual(status["scientific_status"], "PARTIAL")
            self.assertEqual(
                status["technical_status"], "STOPPED_BY_CHEMISTRY_GATE"
            )
            self.assertFalse(status["partial_override_used"])
            self.assertFalse(status["downstream_started"])

    def test_partial_allow_stop_completes_without_downstream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase",
                side_effect=self.phase_runner("PARTIAL"),
            ), patch("atomnet_root_cause_audit.dataset_paths") as downstream, patch(
                "atomnet_root_cause_audit.memmap_1d"
            ) as memmap_loader:
                code = main(
                    self.cli(
                        out,
                        "--allow-partial-chemistry",
                        "--stop-after-chemistry",
                    )
                )
            self.assertEqual(code, 0)
            downstream.assert_not_called()
            memmap_loader.assert_not_called()
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            self.assertTrue((out / "CHEMISTRY_COMPLETE.json").exists())
            status = json.loads((out / "RUN_STATUS.json").read_text())
            self.assertEqual(status["scientific_status"], "PARTIAL")
            self.assertEqual(status["technical_status"], "COMPLETE")
            self.assertTrue(status["partial_override_used"])
            self.assertFalse(status["downstream_started"])

    def test_partial_allow_without_stop_reaches_downstream_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            sentinel = RuntimeError("DOWNSTREAM_SENTINEL")
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase",
                side_effect=self.phase_runner("PARTIAL"),
            ), patch(
                "atomnet_root_cause_audit.dataset_paths", side_effect=sentinel
            ) as downstream:
                code = main(
                    self.cli(
                        out,
                        "--allow-partial-chemistry",
                        "--old-dir",
                        "/old",
                        "--active-dir",
                        "/active",
                        "--both-dir",
                        "/both",
                    )
                )
            self.assertEqual(code, 2)
            downstream.assert_called_once()
            resolved = json.loads(
                (out / "resolved_chemistry_config.json").read_text()
            )
            self.assertTrue(resolved["partial_override_used"])
            self.assertTrue(resolved["downstream_started"])

    def test_pass_stop_exits_zero_without_downstream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase",
                side_effect=self.phase_runner("PASS"),
            ), patch("atomnet_root_cause_audit.dataset_paths") as downstream, patch(
                "atomnet_root_cause_audit.memmap_1d"
            ) as memmap_loader:
                code = main(self.cli(out, "--stop-after-chemistry"))
            self.assertEqual(code, 0)
            downstream.assert_not_called()
            memmap_loader.assert_not_called()
            status = json.loads((out / "RUN_STATUS.json").read_text())
            self.assertEqual(status["scientific_status"], "PASS")
            self.assertEqual(status["technical_status"], "COMPLETE")
            self.assertFalse(status["partial_override_used"])
            self.assertFalse(status["downstream_started"])
            self.assertFalse((out / "RUN_COMPLETE.json").exists())

    def test_nonempty_output_root_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "stale.txt").write_text("stale\n")
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase"
            ) as chemistry:
                with self.assertRaises(SystemExit) as ctx:
                    main(self.cli(out, "--stop-after-chemistry"))
            self.assertEqual(ctx.exception.code, 2)
            chemistry.assert_not_called()
            self.assertEqual((out / "stale.txt").read_text(), "stale\n")

    def test_both_accepted_evidence_arguments_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase"
            ) as chemistry, self.assertRaises(SystemExit) as ctx:
                main(
                    [
                        "--test-dir",
                        "/frozen",
                        "--accepted-recovery-evidence-dir",
                        "/accepted",
                        "--historical-chemistry-audit-dir",
                        "/legacy",
                        "--out",
                        str(out),
                        "--stop-after-chemistry",
                    ]
                )
            self.assertEqual(ctx.exception.code, 2)
            chemistry.assert_not_called()
            self.assertFalse(out.exists())

    def test_chemistry_exception_writes_truthful_error_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            failure = ValueError("CHEMISTRY_SENTINEL")
            with patch(
                "atomnet_root_cause_audit.run_selected50_chemistry_phase",
                side_effect=failure,
            ), patch("atomnet_root_cause_audit.dataset_paths") as downstream, patch(
                "atomnet_root_cause_audit.memmap_1d"
            ) as memmap_loader:
                code = main(self.cli(out, "--stop-after-chemistry"))
            self.assertEqual(code, 2)
            downstream.assert_not_called()
            memmap_loader.assert_not_called()
            self.assertTrue((out / "CHEMISTRY_ERROR.json").exists())
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            status = json.loads((out / "RUN_STATUS.json").read_text())
            self.assertEqual(status["status"], "FAIL")
            self.assertEqual(status["scientific_status"], "UNKNOWN")
            self.assertEqual(status["technical_status"], "ERROR")
            self.assertFalse(status["downstream_started"])
            self.assertIn("CHEMISTRY_SENTINEL", status["error"])

    def test_help_lists_stop_after_chemistry(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as ctx:
            main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--stop-after-chemistry", stdout.getvalue())
        self.assertIn("--accepted-recovery-evidence-dir", stdout.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
