#!/usr/bin/env python3
"""Synthetic tests for the exact-coverage PBS and submission wrappers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import textwrap
import unittest


HERE = Path(__file__).resolve().parent
PBS_NAME = "prepare_exact_coverage_inputs.pbs"
SUBMIT_NAME = "submit_prepare_exact_coverage_inputs.sh"
MATERIALIZER_NAME = "prepare_exact_coverage_inputs.py"
FIXED_TIME = "20260728T120000Z"


def executable(path: Path, body: str) -> None:
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class WrapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.repo = self.root / "repo"
        self.task = self.repo / "analysis_code" / "atomnet_root_cause_audit"
        self.task.mkdir(parents=True)
        for name in (PBS_NAME, SUBMIT_NAME, MATERIALIZER_NAME):
            shutil.copy2(HERE / name, self.task / name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.output = self.root / "output"
        self.log_root = self.root / "logs"
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        for name in ("selected", "old"):
            (self.inputs / name).mkdir()
        (self.inputs / "gps.txt").write_text("synthetic\n", encoding="utf-8")
        self.qsub_log = self.root / "qsub.log"
        self._make_fakes()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Wrapper Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "synthetic wrapper fixture"], check=True)
        self.reviewed_commit = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _make_fakes(self) -> None:
        executable(
            self.bin / "date",
            f"""#!/usr/bin/env bash
            printf '%s\\n' {FIXED_TIME}
            """,
        )
        executable(
            self.bin / "time",
            """#!/usr/bin/env bash
            [[ "$1" == -v && "$2" == -o ]] || exit 90
            report="$3"
            shift 3
            printf 'synthetic time report\\n' >"$report"
            "$@"
            """,
        )
        executable(
            self.bin / "qsub",
            """#!/usr/bin/env bash
            printf 'call\\n' >>"$FAKE_QSUB_LOG"
            printf '%s\\n' "$*" >>"$FAKE_QSUB_LOG"
            printf '%s\\n' "${FAKE_QSUB_STDOUT:-123.server}"
            printf '%s\\n' "${FAKE_QSUB_STDERR:-}" >&2
            exit "${FAKE_QSUB_RC:-0}"
            """,
        )
        executable(
            self.bin / "python",
            r"""#!/usr/bin/env python3
import hashlib, json, os, pathlib, subprocess, sys
if len(sys.argv) > 1 and pathlib.Path(sys.argv[1]).name == "prepare_exact_coverage_inputs.py":
    rc = int(os.environ.get("FAKE_SCI_RC", "0"))
    if rc:
        raise SystemExit(rc)
    out = pathlib.Path(sys.argv[sys.argv.index("--output-root") + 1])
    out.mkdir(parents=True)
    counts = {
        "selected50_active_queries.tsv": 2692,
        "old_active_references.tsv": 19416,
        "selected50_active_query_provenance.tsv": 2692,
        "selected50_active_query_exclusions.tsv": 10,
        "benchmark_query_100.tsv": 101,
        "benchmark_reference_10000.tsv": 10001,
    }
    for name, count in counts.items():
        (out / name).write_text("h\n" * count, encoding="utf-8")
    for name in ("selected50_active_gp_summary.tsv", "input_hashes.json",
                 "resolved_config.json", "environment.json", "output_hashes.json"):
        (out / name).write_text("{}\n", encoding="utf-8")
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in out.iterdir()
    }
    mode = os.environ.get("FAKE_SUMMARY_MODE", "success")
    summary = {
        "status": "PASS", "original_positive_rows": 2700,
        "eligible_positive_rows": 2691, "excluded_positive_rows": 9,
        "unique_eligible_queries": 2691, "frozen_gp_count": 50,
        "old_active_reference_count": 19415,
        "benchmark_subset_counts": {"queries": 100, "references": 10000},
        "output_sha256": hashes,
    }
    if mode == "missing":
        raise SystemExit(0)
    if mode == "malformed":
        (out / "materialization_summary.json").write_text("{", encoding="utf-8")
        raise SystemExit(0)
    if mode == "count":
        summary["eligible_positive_rows"] = 2690
    if mode == "hash":
        summary["output_sha256"]["selected50_active_queries.tsv"] = "0" * 64
    (out / "materialization_summary.json").write_text(
        json.dumps(summary) + "\n", encoding="utf-8")
    raise SystemExit(0)
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""",
        )

    def env(self) -> dict[str, str]:
        value = os.environ.copy()
        value.update(
            {
                "PATH": f"{self.bin}:{value['PATH']}",
                "PBS_JOBID": "123.server",
                "PBS_O_WORKDIR": str(self.repo),
                "ATOMNET_WRAPPER_TEST_ROOT": str(self.root),
                "ATOMNET_OUTPUT_PARENT": str(self.output),
                "ATOMNET_SELECTED50_EVIDENCE_ROOT": str(self.inputs / "selected"),
                "ATOMNET_OLD_TRAINING_CHEMISTRY_ROOT": str(self.inputs / "old"),
                "ATOMNET_GP_LIST": str(self.inputs / "gps.txt"),
                "ATOMNET_PRODUCTION_PYTHON": str(self.bin / "python"),
                "ATOMNET_TIME_BIN": str(self.bin / "time"),
                "ATOMNET_SCHEDULER_LOG_ROOT": str(self.log_root),
                "ATOMNET_QSUB": str(self.bin / "qsub"),
                "FAKE_QSUB_LOG": str(self.qsub_log),
                "ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT": self.reviewed_commit,
            }
        )
        return value

    def run_pbs(self, **updates: str) -> subprocess.CompletedProcess[str]:
        env = self.env()
        env.update(updates)
        return subprocess.run(
            ["bash", str(self.task / PBS_NAME)], cwd=self.repo, env=env,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def run_submit(self, *args: str, **updates: str) -> subprocess.CompletedProcess[str]:
        env = self.env()
        env.update(updates)
        return subprocess.run(
            ["bash", str(self.task / SUBMIT_NAME), *args], cwd=self.repo, env=env,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    @property
    def run_root(self) -> Path:
        return self.output / f"exact_coverage_inputs_{FIXED_TIME}_123.server"

    def test_render_only_performs_no_qsub_and_has_no_queue(self) -> None:
        result = self.run_submit("--render-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.qsub_log.exists())
        self.assertNotIn(" -q ", result.stdout)
        fields = dict(line.split("=", 1) for line in result.stdout.splitlines())
        stdout_path = fields["scheduler_stdout"]
        stderr_path = fields["scheduler_stderr"]
        self.assertNotEqual(stdout_path, stderr_path)
        self.assertTrue(stdout_path.endswith(".stdout.log"))
        self.assertTrue(stderr_path.endswith(".stderr.log"))
        self.assertFalse(stdout_path.endswith("/"))
        self.assertFalse(stderr_path.endswith("/"))
        self.assertIn(f"-o {stdout_path}", fields["qsub_command"])
        self.assertIn(f"-e {stderr_path}", fields["qsub_command"])

    def test_separate_render_invocations_use_distinct_tags(self) -> None:
        first = self.run_submit("--render-only")
        second = self.run_submit("--render-only")
        first_fields = dict(line.split("=", 1) for line in first.stdout.splitlines())
        second_fields = dict(line.split("=", 1) for line in second.stdout.splitlines())
        self.assertNotEqual(first_fields["scheduler_stdout"], second_fields["scheduler_stdout"])

    def test_qsub_invoked_exactly_once_and_fields_printed(self) -> None:
        result = self.run_submit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.qsub_log.read_text().count("call\n"), 1)
        for field in ("job_id=", "scheduler_stdout=", "scheduler_stderr=", "qsub_command="):
            self.assertIn(field, result.stdout)
        fields = dict(line.split("=", 1) for line in result.stdout.splitlines())
        qsub_args = self.qsub_log.read_text().splitlines()[1]
        self.assertIn(f"-o {fields['scheduler_stdout']}", qsub_args)
        self.assertIn(f"-e {fields['scheduler_stderr']}", qsub_args)

    def test_dirty_and_uncommitted_relevant_files_reject_submission(self) -> None:
        (self.task / PBS_NAME).write_text("# dirty\n", encoding="utf-8")
        result = self.run_submit()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())
        subprocess.run(["git", "-C", str(self.repo), "restore", str(self.task / PBS_NAME)], check=True)
        subprocess.run(
            ["git", "-C", str(self.repo), "rm", "--cached", "-q", str(self.task / SUBMIT_NAME)],
            check=True,
        )
        result = self.run_submit()
        self.assertNotEqual(result.returncode, 0)

    def test_qsub_failure_status_is_preserved(self) -> None:
        result = self.run_submit(FAKE_QSUB_RC="37", FAKE_QSUB_STDERR="rejected")
        self.assertEqual(result.returncode, 37)
        self.assertIn("qsub_stderr=rejected", result.stdout)

    def test_pbs_jobid_guard_precedes_writes(self) -> None:
        result = self.run_pbs(PBS_JOBID="")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_scientific_failure_is_preserved(self) -> None:
        result = self.run_pbs(FAKE_SCI_RC="23")
        self.assertEqual(result.returncode, 23, result.stderr)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["scientific_exit_code"], 23)
        self.assertFalse((self.run_root / "artifacts").exists())

    def test_missing_malformed_count_and_hash_fail_validation(self) -> None:
        for index, mode in enumerate(("missing", "malformed", "count", "hash")):
            with self.subTest(mode=mode):
                job = f"{index}.server"
                result = self.run_pbs(PBS_JOBID=job, FAKE_SUMMARY_MODE=mode)
                self.assertNotEqual(result.returncode, 0)
                root = self.output / f"exact_coverage_inputs_{FIXED_TIME}_{job}"
                status = json.loads((root / "wrapper_status.json").read_text())
                self.assertEqual(status["status"], "FAIL")
                self.assertEqual(status["failing_stage"], "completion_validation")

    def test_successful_completion_produces_pass_status(self) -> None:
        result = self.run_pbs()
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "PASS")
        self.assertTrue(status["completion_validated"])
        self.assertEqual(status["scientific_exit_code"], 0)
        self.assertEqual(status["expected_materializer_commit"], self.reviewed_commit)
        expected_blob = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", f"{self.reviewed_commit}:analysis_code/atomnet_root_cause_audit/{MATERIALIZER_NAME}"],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        self.assertEqual(status["materializer_blob_hash"], expected_blob)

    def test_committed_materializer_change_after_review_is_rejected(self) -> None:
        with (self.task / MATERIALIZER_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# changed after review\n")
        subprocess.run(["git", "-C", str(self.repo), "add", str(self.task / MATERIALIZER_NAME)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "change materializer"], check=True)
        result = self.run_pbs()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        submit = self.run_submit()
        self.assertNotEqual(submit.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_uncommitted_materializer_change_is_rejected_before_output(self) -> None:
        with (self.task / MATERIALIZER_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# dirty\n")
        result = self.run_pbs()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        submit = self.run_submit()
        self.assertNotEqual(submit.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_unknown_expected_commit_fails_before_output(self) -> None:
        result = self.run_pbs(ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT="0" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_later_wrapper_only_commit_is_allowed(self) -> None:
        with (self.task / PBS_NAME).open("a", encoding="utf-8") as handle:
            handle.write("\n# later reviewed wrapper-only commit\n")
        subprocess.run(["git", "-C", str(self.repo), "add", str(self.task / PBS_NAME)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "wrapper only"], check=True)
        result = self.run_pbs()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_run_root_collision_fails(self) -> None:
        self.run_root.mkdir(parents=True)
        result = self.run_pbs()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(self.run_root.iterdir()), [])

    def test_fake_paths_cannot_escape_synthetic_root(self) -> None:
        result = self.run_pbs(ATOMNET_OUTPUT_PARENT="/var/tmp/escape")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("escapes", result.stderr)

    def test_production_paths_are_defaults(self) -> None:
        pbs = (HERE / PBS_NAME).read_text(encoding="utf-8")
        submit = (HERE / SUBMIT_NAME).read_text(encoding="utf-8")
        self.assertIn("/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet", pbs)
        self.assertIn("selected50_accepted_chemistry_evidence_final_20260727T174523Z", pbs)
        self.assertIn("atomnet_audit_py3108_rdkit2026_3_4/bin/python", pbs)
        self.assertIn("pbs_scheduler_logs/exact_coverage_input_materialization", submit)


if __name__ == "__main__":
    unittest.main()
