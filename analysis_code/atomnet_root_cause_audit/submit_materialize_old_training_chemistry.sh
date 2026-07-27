#!/bin/bash
set -Eeuo pipefail

RENDER_ONLY=0
if [[ "${1:-}" == "--render-only" && "$#" -eq 1 ]]; then
  RENDER_ONLY=1
elif [[ "$#" -ne 0 ]]; then
  echo "usage: $0 [--render-only]" >&2
  exit 2
fi

REPO=/rds/general/user/mm3222/home/AtomNet
PBS_SCRIPT="$REPO/analysis_code/atomnet_root_cause_audit/materialize_old_training_chemistry.pbs"
SCHEDULER_LOG_ROOT=/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet/pbs_scheduler_logs/old_training_chemistry
QSUB_BIN=qsub

TEST_MODE="${OLD_CHEMISTRY_TEST_MODE:-0}"
if [[ "$RENDER_ONLY" -eq 1 && "$TEST_MODE" != 0 ]]; then
  echo "ERROR: --render-only uses production defaults and cannot use test mode" >&2
  exit 2
fi
if [[ "$TEST_MODE" == 1 ]]; then
  TEST_ROOT="${OLD_CHEMISTRY_TEST_ROOT:?test root is required}"
  QSUB_BIN="$(command -v qsub)"
  SCHEDULER_LOG_ROOT="$TEST_ROOT/scheduler_logs"
  case "$(realpath -m "$QSUB_BIN")/" in
    "$(realpath -m "$TEST_ROOT")"/*) ;;
    *)
      echo "ERROR: fake qsub must be inside the test root" >&2
      exit 2
      ;;
  esac
elif [[ "$TEST_MODE" != 0 ]]; then
  echo "ERROR: invalid OLD_CHEMISTRY_TEST_MODE" >&2
  exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SUBMISSION_TAG="${STAMP}_$$_${RANDOM}"
STDOUT_PATH="$SCHEDULER_LOG_ROOT/${SUBMISSION_TAG}.stdout.log"
STDERR_PATH="$SCHEDULER_LOG_ROOT/${SUBMISSION_TAG}.stderr.log"
QSUB_COMMAND=("$QSUB_BIN" -o "$STDOUT_PATH" -e "$STDERR_PATH" "$PBS_SCRIPT")

printf 'qsub_command='
printf '%q ' "${QSUB_COMMAND[@]}"
printf '\n'
if [[ "$RENDER_ONLY" -eq 1 ]]; then
  exit 0
fi

TASK_FILES=(
  analysis_code/atomnet_root_cause_audit/materialize_old_training_chemistry.pbs
  analysis_code/atomnet_root_cause_audit/materialize_old_training_chemistry.py
  analysis_code/atomnet_root_cause_audit/training_chemistry_contracts.py
  analysis_code/atomnet_root_cause_audit/submit_materialize_old_training_chemistry.sh
)

if [[ "$TEST_MODE" == 0 ]]; then
  cd "$REPO"
  for task_file in "${TASK_FILES[@]}"; do
    git ls-files --error-unmatch "$task_file" >/dev/null
    git diff --quiet HEAD -- "$task_file"
  done
fi

mkdir -p "$SCHEDULER_LOG_ROOT"

JOB_ID="$("${QSUB_COMMAND[@]}")"
printf 'job_id=%s\n' "$JOB_ID"
printf 'scheduler_stdout=%s\n' "$STDOUT_PATH"
printf 'scheduler_stderr=%s\n' "$STDERR_PATH"
