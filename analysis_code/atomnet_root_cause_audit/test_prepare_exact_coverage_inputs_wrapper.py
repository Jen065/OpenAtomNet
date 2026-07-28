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
TEST_NAME = "test_prepare_exact_coverage_inputs_wrapper.py"
FIXED_TIME = "20260728T120000Z"
REVIEWED_MATERIALIZER_COMMIT = "6e853bf91f7fdcad4cf2d85663ec06557c4fac9b"
REVIEWED_MATERIALIZER_BLOB = "55479810b4b254d8f8ae4414862c6e940eedc711"
OLD_REVIEWED_MATERIALIZER_COMMIT = "89244879765064af3a1372d71f9b3d35b5df1184"


def executable(path: Path, body: str) -> None:
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class WrapperTests(unittest.TestCase):
    def test_production_pin_is_new_reviewed_materializer(self) -> None:
        pbs = (HERE / PBS_NAME).read_text(encoding="utf-8")
        submit = (HERE / SUBMIT_NAME).read_text(encoding="utf-8")
        expected_assignment = (
            f'EXPECTED_MATERIALIZER_COMMIT="{REVIEWED_MATERIALIZER_COMMIT}"'
        )
        for wrapper in (pbs, submit):
            self.assertIn(expected_assignment, wrapper)
            self.assertNotIn(OLD_REVIEWED_MATERIALIZER_COMMIT, wrapper)

        repo = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--show-toplevel"],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        materializer_rel = (
            f"analysis_code/atomnet_root_cause_audit/{MATERIALIZER_NAME}"
        )
        committed_blob = subprocess.run(
            [
                "git", "-C", repo, "rev-parse",
                f"{REVIEWED_MATERIALIZER_COMMIT}:{materializer_rel}",
            ],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        current_blob = subprocess.run(
            ["git", "-C", repo, "hash-object", str(HERE / MATERIALIZER_NAME)],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        self.assertEqual(committed_blob, REVIEWED_MATERIALIZER_BLOB)
        self.assertEqual(current_blob, REVIEWED_MATERIALIZER_BLOB)

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.repo = self.root / "repo"
        self.task = self.repo / "analysis_code" / "atomnet_root_cause_audit"
        self.task.mkdir(parents=True)
        for name in (PBS_NAME, SUBMIT_NAME, MATERIALIZER_NAME, TEST_NAME):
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
        self.python_log = self.root / "python.log"
        self.science_log = self.root / "science.log"
        self.runtime_lib = self.root / "runtime-lib"
        self.runtime_lib.mkdir()
        (self.runtime_lib / "libpython3.10.so.1.0").symlink_to(
            "/sw-eb/software/Python/3.10.8-GCCcore-12.2.0/lib/libpython3.10.so.1.0"
        )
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
            if [[ "${FAKE_TIME_MODE:-}" == prelaunch_failure ]]; then
                exit 90
            fi
            "$@"
            scientific_rc=$?
            if [[ "${FAKE_TIME_MODE:-}" == postscience_report_failure ]]; then
                exit 74
            fi
            printf 'synthetic time report\\n' >"$report" || exit 75
            exit "$scientific_rc"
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
with open(os.environ["FAKE_PYTHON_LOG"], "a", encoding="utf-8") as log:
    log.write(repr(sys.argv[1:]) + "\n")
if sys.argv[1:2] == ["-c"]:
    if os.environ.get("FAKE_PYTHON_START_RC"):
        raise SystemExit(int(os.environ["FAKE_PYTHON_START_RC"]))
    print(os.environ.get("FAKE_PYTHON_VERSION", "3.10.8"))
    print(os.environ.get("FAKE_RDKIT_VERSION", "2026.03.4"))
    raise SystemExit(0)
if len(sys.argv) > 1 and pathlib.Path(sys.argv[1]).name == "prepare_exact_coverage_inputs.py":
    pathlib.Path(os.environ["FAKE_SCIENCE_LOG"]).write_text("started\n", encoding="utf-8")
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
                "ATOMNET_TEST_PYTHON_RUNTIME_LIB": str(self.runtime_lib),
                "ATOMNET_TIME_BIN": str(self.bin / "time"),
                "ATOMNET_SCHEDULER_LOG_ROOT": str(self.log_root),
                "ATOMNET_QSUB": str(self.bin / "qsub"),
                "FAKE_QSUB_LOG": str(self.qsub_log),
                "FAKE_PYTHON_LOG": str(self.python_log),
                "FAKE_SCIENCE_LOG": str(self.science_log),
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

    def test_dirty_wrapper_test_rejects_submission_before_qsub(self) -> None:
        with (self.task / TEST_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# dirty\n")
        result = self.run_submit()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_dirty_wrapper_test_rejects_render_only_before_qsub(self) -> None:
        with (self.task / TEST_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# dirty\n")
        result = self.run_submit("--render-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_untracked_wrapper_rejects_render_only_before_qsub(self) -> None:
        subprocess.run(
            ["git", "-C", str(self.repo), "rm", "--cached", "-q",
             str(self.task / SUBMIT_NAME)],
            check=True,
        )
        result = self.run_submit("--render-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_unknown_expected_commit_rejects_submission_before_qsub(self) -> None:
        result = self.run_submit(ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT="0" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_unknown_expected_commit_rejects_render_only_before_qsub(self) -> None:
        result = self.run_submit(
            "--render-only", ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT="0" * 40
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_render_only_materializer_divergence_rejects_before_qsub(self) -> None:
        with (self.task / MATERIALIZER_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# dirty materializer\n")
        result = self.run_submit("--render-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.qsub_log.exists())

    def test_qsub_failure_status_is_preserved(self) -> None:
        result = self.run_submit(FAKE_QSUB_RC="37", FAKE_QSUB_STDERR="rejected")
        self.assertEqual(result.returncode, 37)
        self.assertIn("qsub_stderr=rejected", result.stdout)

    def test_pbs_jobid_guard_precedes_writes(self) -> None:
        result = self.run_pbs(PBS_JOBID="")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_missing_libpython_fails_before_run_root(self) -> None:
        (self.runtime_lib / "libpython3.10.so.1.0").unlink()
        result = self.run_pbs()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.python_log.exists())

    def test_wrong_or_unreadable_libpython_fails_before_run_root(self) -> None:
        libpython = self.runtime_lib / "libpython3.10.so.1.0"
        for mode in ("wrong_type", "unreadable"):
            with self.subTest(mode=mode):
                if libpython.exists():
                    if libpython.is_dir():
                        libpython.rmdir()
                    else:
                        libpython.unlink()
                if mode == "wrong_type":
                    libpython.mkdir()
                else:
                    libpython.write_bytes(b"synthetic\n")
                    libpython.chmod(0)
                result = self.run_pbs()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())
                if libpython.exists() and not libpython.is_dir():
                    libpython.chmod(0o600)

    def test_python_cannot_start_and_no_python_metadata_precedes_bootstrap(self) -> None:
        result = self.run_pbs(FAKE_PYTHON_START_RC="71")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        calls = self.python_log.read_text().splitlines()
        self.assertEqual(len(calls), 1)
        self.assertIn("'-c'", calls[0])

    def test_runtime_preflight_failure_has_no_run_or_scientific_start(self) -> None:
        result = self.run_pbs(FAKE_PYTHON_START_RC="71")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.science_log.exists())

    def test_wrong_python_version_fails_before_run_root(self) -> None:
        result = self.run_pbs(FAKE_PYTHON_VERSION="3.10.9")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_wrong_rdkit_version_fails_before_run_root(self) -> None:
        result = self.run_pbs(FAKE_RDKIT_VERSION="2026.03.5")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_successful_preflight_exports_runtime_library_path(self) -> None:
        inherited = str(self.root / "inherited-lib")
        result = self.run_pbs(LD_LIBRARY_PATH=inherited)
        self.assertEqual(result.returncode, 0, result.stderr)
        environment = (self.run_root / "environment.txt").read_text()
        expected = f"{self.runtime_lib}:{inherited}"
        self.assertIn(f"effective_ld_library_path={expected}\n", environment)
        self.assertIn(f"LD_LIBRARY_PATH={expected}\n", environment)

    def test_dirty_wrapper_test_rejects_pbs_before_run_root(self) -> None:
        with (self.task / TEST_NAME).open("a", encoding="utf-8") as handle:
            handle.write("# dirty\n")
        result = self.run_pbs()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_scientific_failure_is_preserved(self) -> None:
        result = self.run_pbs(FAKE_SCI_RC="17")
        self.assertEqual(result.returncode, 17, result.stderr)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["wrapper_exit_code"], 17)
        self.assertEqual(status["scientific_exit_code"], 17)
        self.assertFalse((self.run_root / "artifacts").exists())
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

    def assert_metadata_write_failure(
        self, stage: str, expected_stage: str, science_started: bool
    ) -> None:
        result = self.run_pbs(ATOMNET_TEST_FAIL_METADATA_WRITE=stage)
        self.assertNotEqual(result.returncode, 0)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["failing_stage"], expected_stage)
        self.assertEqual(status["wrapper_exit_code"], result.returncode)
        if not science_started:
            self.assertIsNone(status["scientific_exit_code"])
        self.assertEqual(self.science_log.exists(), science_started)
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

    def test_source_commit_write_failure(self) -> None:
        self.assert_metadata_write_failure(
            "source_commit", "metadata_source_commit", False
        )

    def test_source_hashes_write_failure(self) -> None:
        self.assert_metadata_write_failure(
            "source_hashes", "metadata_source_hashes", False
        )

    def test_command_write_failure(self) -> None:
        self.assert_metadata_write_failure("command", "metadata_command", False)

    def test_environment_write_failure(self) -> None:
        self.assert_metadata_write_failure(
            "environment", "metadata_environment", False
        )

    def test_time_fails_before_launching_science(self) -> None:
        result = self.run_pbs(FAKE_TIME_MODE="prelaunch_failure")
        self.assertEqual(result.returncode, 90)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["wrapper_exit_code"], 90)
        self.assertIsNone(status["scientific_exit_code"])
        self.assertEqual(status["time_wrapper_exit_code"], 90)
        self.assertEqual(status["failing_stage"], "scientific_exit_capture")
        self.assertFalse(self.science_log.exists())
        self.assert_no_time_temporaries()

    def assert_no_time_temporaries(self) -> None:
        self.assertEqual(list(self.run_root.glob(".time_verbose.*.tmp")), [])
        self.assertEqual(list(self.run_root.glob(".scientific_exit.*.tmp")), [])

    def test_science_zero_postscience_time_report_failure(self) -> None:
        result = self.run_pbs(FAKE_TIME_MODE="postscience_report_failure")
        self.assertEqual(result.returncode, 74)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["wrapper_exit_code"], 74)
        self.assertEqual(status["scientific_exit_code"], 0)
        self.assertEqual(status["time_wrapper_exit_code"], 74)
        self.assertEqual(status["failing_stage"], "time_verbose_generation")
        self.assertTrue(self.science_log.exists())
        self.assert_no_time_temporaries()

    def test_science_seventeen_time_reporting_succeeds(self) -> None:
        result = self.run_pbs(FAKE_SCI_RC="17")
        self.assertEqual(result.returncode, 17)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["wrapper_exit_code"], 17)
        self.assertEqual(status["scientific_exit_code"], 17)
        self.assertEqual(status["time_wrapper_exit_code"], 17)
        self.assertTrue((self.run_root / "time_verbose.txt").is_file())
        self.assert_no_time_temporaries()

    def test_science_seventeen_and_time_report_failure(self) -> None:
        result = self.run_pbs(
            FAKE_SCI_RC="17", FAKE_TIME_MODE="postscience_report_failure"
        )
        self.assertEqual(result.returncode, 17)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["wrapper_exit_code"], 17)
        self.assertEqual(status["scientific_exit_code"], 17)
        self.assertEqual(status["time_wrapper_exit_code"], 74)
        self.assertEqual(status["failing_stage"], "time_verbose_generation")
        self.assert_no_time_temporaries()

    def test_time_report_atomic_publication_failure_after_science(self) -> None:
        result = self.run_pbs(ATOMNET_TEST_TIME_REPORT_PUBLICATION_FAILURE="1")
        self.assertEqual(result.returncode, 74)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["scientific_exit_code"], 0)
        self.assertEqual(status["time_wrapper_exit_code"], 0)
        self.assertEqual(status["failing_stage"], "time_verbose_publication")
        self.assertFalse((self.run_root / "time_verbose.txt").exists())
        self.assert_no_time_temporaries()

    def test_missing_malformed_or_unwritable_child_exit_fails_closed(self) -> None:
        for index, mode in enumerate(("missing", "malformed", "unwritable")):
            with self.subTest(mode=mode):
                job = f"child-exit-{index}.server"
                result = self.run_pbs(
                    PBS_JOBID=job, ATOMNET_TEST_CHILD_EXIT_MODE=mode
                )
                self.assertNotEqual(result.returncode, 0)
                root = self.output / f"exact_coverage_inputs_{FIXED_TIME}_{job}"
                status = json.loads((root / "wrapper_status.json").read_text())
                self.assertIsNone(status["scientific_exit_code"])
                self.assertEqual(status["failing_stage"], "scientific_exit_capture")
                self.assertNotEqual(status["wrapper_exit_code"], 0)
                self.assertEqual(list(root.glob(".time_verbose.*.tmp")), [])
                self.assertEqual(list(root.glob(".scientific_exit.*.tmp")), [])

    def test_exit_code_write_failure(self) -> None:
        result = self.run_pbs(ATOMNET_TEST_FAIL_METADATA_WRITE="exit_code")
        self.assertNotEqual(result.returncode, 0)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["failing_stage"], "metadata_exit_code")
        self.assertEqual(status["wrapper_exit_code"], result.returncode)
        self.assertEqual(status["scientific_exit_code"], 0)
        self.assertTrue(self.science_log.exists())
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

    def test_partial_pass_serialization_uses_fresh_fail_temporary(self) -> None:
        result = self.run_pbs(ATOMNET_TEST_STATUS_SERIALIZATION_FAILURE="PASS")
        self.assertEqual(result.returncode, 73)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["wrapper_exit_code"], 73)
        paths = (self.root / "status-temp-paths.log").read_text().splitlines()
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

    def test_pass_atomic_rename_failure_uses_fresh_fail_temporary(self) -> None:
        result = self.run_pbs(ATOMNET_TEST_STATUS_RENAME_FAILURE="PASS")
        self.assertEqual(result.returncode, 74)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "FAIL")
        self.assertEqual(status["wrapper_exit_code"], 74)
        paths = (self.root / "status-temp-paths.log").read_text().splitlines()
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

    def test_fail_serialization_preserves_original_exit(self) -> None:
        result = self.run_pbs(
            FAKE_SCI_RC="17", ATOMNET_TEST_STATUS_SERIALIZATION_FAILURE="FAIL"
        )
        self.assertEqual(result.returncode, 17)
        self.assertFalse((self.run_root / "wrapper_status.json").exists())
        self.assertEqual(list(self.run_root.glob(".wrapper_status.*.tmp")), [])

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
                self.assertNotEqual(status["wrapper_exit_code"], 0)
                self.assertEqual(status["scientific_exit_code"], 0)

    def test_successful_completion_produces_pass_status(self) -> None:
        result = self.run_pbs()
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads((self.run_root / "wrapper_status.json").read_text())
        self.assertEqual(status["status"], "PASS")
        self.assertEqual(status["wrapper_exit_code"], 0)
        self.assertTrue(status["completion_validated"])
        self.assertEqual(status["scientific_exit_code"], 0)
        self.assertEqual(status["expected_materializer_commit"], self.reviewed_commit)
        execution_head = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        self.assertEqual(status["execution_head_commit"], execution_head)
        expected_blob = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", f"{self.reviewed_commit}:analysis_code/atomnet_root_cause_audit/{MATERIALIZER_NAME}"],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        self.assertEqual(status["materializer_blob_hash"], expected_blob)
        source_metadata = json.loads((self.run_root / "source_hashes.json").read_text())
        expected_rels = {
            f"analysis_code/atomnet_root_cause_audit/{name}"
            for name in (MATERIALIZER_NAME, PBS_NAME, SUBMIT_NAME, TEST_NAME)
        }
        self.assertEqual(set(source_metadata["sources"]), expected_rels)
        for details in source_metadata["sources"].values():
            self.assertRegex(details["git_blob"], r"^[0-9a-f]{40}$")
            self.assertRegex(details["sha256"], r"^[0-9a-f]{64}$")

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
        self.assertIn("/sw-eb/software/Python/3.10.8-GCCcore-12.2.0/lib", pbs)
        self.assertIn("pbs_scheduler_logs/exact_coverage_input_materialization", submit)


if __name__ == "__main__":
    unittest.main()
