from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from atomnet_release.cli import main
from atomnet_release.ids import release_row_id


def public_row(source_row_id: int, *, target: str = "TARGET", **changes):
    row = {
        "dataset_id": "dataset_test",
        "source_block": "block",
        "source_row_id": source_row_id,
        "pair_id": f"pair-{source_row_id}",
        "compound_id": f"compound-{source_row_id}",
        "target_id": target,
        "gp": target,
        "activity_label": 1,
        "negative_source": "not_applicable_active",
        "pose_policy": "single_effective_model",
        "pose_qc_status": "pass",
        "voxelisation_qc_status": "not_applicable",
        "receptor_path": "receptors/receptor.pdbqt",
        "docked_pose_path": f"docked/ligand-{source_row_id}.pdbqt",
        "voxel_path": None,
    }
    row["release_row_id"] = release_row_id(
        row["dataset_id"], row["source_block"], row["source_row_id"]
    )
    row.update(changes)
    return row


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_tsv(path: Path, rows, *, compressed: bool = False) -> None:
    rows = list(rows)
    opener = gzip.open if compressed else path.open
    kwargs = {"mode": "wt", "encoding": "utf-8", "newline": ""}
    with opener(path, **kwargs) if compressed else opener(**kwargs) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def run_preflight(capsys, source: Path, output: Path, *extra: str):
    code = main(
        [
            "materialise",
            "--source",
            str(source),
            "--output",
            str(output),
            "--target",
            "TARGET",
            "--max-rows",
            "2",
            *extra,
        ]
    )
    return code, json.loads(capsys.readouterr().out)


def test_synthetic_cli_smoke(capsys) -> None:
    root = Path(__file__).resolve().parents[1] / "examples" / "synthetic_target"
    assert main(["validate", str(root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"negative": 1, "positive": 1, "rows": 2, "valid": True}


@pytest.mark.parametrize("suffix", [".jsonl", ".tsv", ".tsv.gz"])
def test_explicit_manifest_formats(tmp_path: Path, capsys, suffix: str) -> None:
    source = tmp_path / f"rows{suffix}"
    rows = [public_row(0)]
    if suffix == ".jsonl":
        write_jsonl(source, rows)
    else:
        write_tsv(source, rows, compressed=suffix.endswith(".gz"))
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 0
    assert result["rows_examined"] == result["matching_rows_found"] == 1
    assert result["dry_run"] is True


def test_source_directory_and_missing_file_rejected(tmp_path: Path, capsys) -> None:
    code, result = run_preflight(capsys, tmp_path, tmp_path / "output")
    assert code == 2
    assert "regular file" in result["validation_failures"][0]["error"]
    code, result = run_preflight(capsys, tmp_path / "missing.jsonl", tmp_path / "output")
    assert code == 2
    assert "does not exist" in result["validation_failures"][0]["error"]


def test_positive_max_rows_enforced(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [public_row(0)])
    code = main(
        [
            "materialise", "--source", str(source), "--output", str(tmp_path / "out"),
            "--target", "TARGET", "--max-rows", "0",
        ]
    )
    assert code == 2
    assert "must be positive" in json.loads(capsys.readouterr().out)["validation_failures"][0]["error"]


def test_stops_immediately_at_matching_bound_and_writes_nothing(
    tmp_path: Path, capsys
) -> None:
    source = tmp_path / "rows.jsonl"
    source.write_text(
        json.dumps(public_row(0)) + "\n" + "{this is deliberately unreadable}\n",
        encoding="utf-8",
    )
    output = tmp_path / "must-not-exist"
    code = main(
        [
            "materialise", "--source", str(source), "--output", str(output),
            "--target", "TARGET", "--max-rows", "1",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert code == 0 and result["rows_examined"] == 1
    assert not output.exists()


def test_filters_by_target_id(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [public_row(0, target="OTHER"), public_row(1)])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 0
    assert result["rows_examined"] == 2
    assert result["matching_rows_found"] == 1


def test_target_field_disagreement_fails(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [public_row(0, gp="OTHER")])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 2
    assert "disagrees" in result["validation_failures"][0]["error"]


def test_no_match_and_invalid_selected_row_fail(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [public_row(0, target="OTHER")])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 2 and "no rows match" in result["validation_failures"][-1]["error"]
    write_jsonl(source, [public_row(0, negative_source=None)])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 2 and result["rows_selected"] == 1


def test_duplicate_id_and_absolute_path_fail(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    row = public_row(0)
    write_jsonl(source, [row, row])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 2
    assert "duplicate release_row_id" in result["validation_failures"][0]["error"]
    write_jsonl(source, [public_row(1, receptor_path="/private/receptor.pdbqt")])
    code, result = run_preflight(capsys, source, tmp_path / "output")
    assert code == 2 and "release-relative" in result["validation_failures"][0]["error"]


def test_bounded_private_source_root_checks(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    private_root = tmp_path / "private-root"
    receptor = private_root / "receptors" / "receptor.pdbqt"
    receptor.parent.mkdir(parents=True)
    receptor.write_text("synthetic", encoding="utf-8")
    write_jsonl(source, [public_row(0)])
    code, result = run_preflight(
        capsys, source, tmp_path / "output", "--private-source-root", str(private_root)
    )
    assert code == 0
    assert result["referenced_receptor_files"][0]["existence"] == "present"
    assert result["referenced_docked_ligand_files"][0]["existence"] == "missing"


def test_report_overwrite_refusal(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rows.jsonl"
    report = tmp_path / "reports" / "preflight.json"
    write_jsonl(source, [public_row(0)])
    code, _ = run_preflight(
        capsys, source, tmp_path / "output", "--report", str(report)
    )
    assert code == 0 and report.is_file()
    with pytest.raises(FileExistsError):
        run_preflight(capsys, source, tmp_path / "output", "--report", str(report))


def test_execute_remains_unavailable(tmp_path: Path) -> None:
    source = tmp_path / "rows.jsonl"
    write_jsonl(source, [public_row(0)])
    with pytest.raises(NotImplementedError):
        main(
            [
                "materialise", "--source", str(source), "--output", str(tmp_path / "out"),
                "--target", "TARGET", "--max-rows", "1", "--execute",
            ]
        )
