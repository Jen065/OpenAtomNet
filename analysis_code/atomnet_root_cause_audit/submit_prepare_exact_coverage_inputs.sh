#!/usr/bin/env bash
set -Eeuo pipefail

readonly REL_DIR="analysis_code/atomnet_root_cause_audit"
readonly PBS_REL="${REL_DIR}/prepare_exact_coverage_inputs.pbs"
readonly MATERIALIZER_REL="${REL_DIR}/prepare_exact_coverage_inputs.py"
readonly SUBMIT_REL="${REL_DIR}/submit_prepare_exact_coverage_inputs.sh"
readonly TEST_REL="${REL_DIR}/test_prepare_exact_coverage_inputs_wrapper.py"
readonly DEFAULT_LOG_ROOT="/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet/pbs_scheduler_logs/exact_coverage_input_materialization"
readonly EXPECTED_MATERIALIZER_COMMIT="6e853bf91f7fdcad4cf2d85663ec06557c4fac9b"

usage() {
    printf 'Usage: %s [--render-only]\n' "$0"
}

RENDER_ONLY=false
case "${1:-}" in
    "") ;;
    --render-only) RENDER_ONLY=true ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)" || {
    printf 'ERROR: wrapper is not in a Git worktree\n' >&2
    exit 2
}
PBS_SCRIPT="${REPO_ROOT}/${PBS_REL}"
LOG_ROOT="${ATOMNET_SCHEDULER_LOG_ROOT:-$DEFAULT_LOG_ROOT}"
QSUB="${ATOMNET_QSUB:-qsub}"

if [[ -n "${ATOMNET_SCHEDULER_LOG_ROOT:-}${ATOMNET_QSUB:-}" && -z "${ATOMNET_WRAPPER_TEST_ROOT:-}" ]]; then
    printf 'ERROR: submission overrides require ATOMNET_WRAPPER_TEST_ROOT\n' >&2
    exit 2
fi
if [[ -n "${ATOMNET_WRAPPER_TEST_ROOT:-}" ]]; then
    test_root="$(realpath -m "$ATOMNET_WRAPPER_TEST_ROOT")"
    for path in "$LOG_ROOT" "$QSUB"; do
        resolved="$(realpath -m "$path")"
        [[ "$resolved" == "$test_root" || "$resolved" == "$test_root/"* ]] || {
            printf 'ERROR: test path escapes ATOMNET_WRAPPER_TEST_ROOT: %s\n' "$path" >&2
            exit 2
        }
    done
fi
PINNED_COMMIT="$EXPECTED_MATERIALIZER_COMMIT"
if [[ -n "${ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT:-}" ]]; then
    [[ -n "${ATOMNET_WRAPPER_TEST_ROOT:-}" ]] || {
        printf 'ERROR: test commit override requires ATOMNET_WRAPPER_TEST_ROOT\n' >&2
        exit 2
    }
    [[ "$(realpath -m "$REPO_ROOT")" == "$test_root/"* ]] || {
        printf 'ERROR: test repository escapes ATOMNET_WRAPPER_TEST_ROOT\n' >&2
        exit 2
    }
    PINNED_COMMIT="$ATOMNET_TEST_EXPECTED_MATERIALIZER_COMMIT"
fi
git -C "$REPO_ROOT" cat-file -e "${PINNED_COMMIT}^{commit}" 2>/dev/null || {
    printf 'ERROR: expected materializer commit does not resolve: %s\n' "$PINNED_COMMIT" >&2
    exit 2
}
git -C "$REPO_ROOT" cat-file -e "${PINNED_COMMIT}:${MATERIALIZER_REL}" 2>/dev/null || {
    printf 'ERROR: materializer is absent from expected commit: %s\n' "$PINNED_COMMIT" >&2
    exit 2
}
SOURCE_RELS=("$MATERIALIZER_REL" "$PBS_REL" "$SUBMIT_REL" "$TEST_REL")
for rel in "${SOURCE_RELS[@]}"; do
    git -C "$REPO_ROOT" ls-files --error-unmatch "$rel" >/dev/null 2>&1 || {
        printf 'ERROR: relevant task file is uncommitted: %s\n' "$rel" >&2
        exit 2
    }
done
git -C "$REPO_ROOT" diff --quiet HEAD -- "${SOURCE_RELS[@]}" &&
git -C "$REPO_ROOT" diff --cached --quiet HEAD -- "${SOURCE_RELS[@]}" || {
    printf 'ERROR: relevant task files are modified\n' >&2
    exit 2
}
expected_blob="$(git -C "$REPO_ROOT" rev-parse "${PINNED_COMMIT}:${MATERIALIZER_REL}")" || exit 2
current_blob="$(git -C "$REPO_ROOT" hash-object "$REPO_ROOT/$MATERIALIZER_REL")" || exit 2
[[ "$current_blob" == "$expected_blob" ]] || {
    printf 'ERROR: current materializer differs from expected commit %s\n' "$PINNED_COMMIT" >&2
    exit 2
}

submission_tag="$(date -u +%Y%m%dT%H%M%SZ)_$$_$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')"
SCHEDULER_STDOUT="${LOG_ROOT}/${submission_tag}.stdout.log"
SCHEDULER_STDERR="${LOG_ROOT}/${submission_tag}.stderr.log"
QSUB_COMMAND=("$QSUB" -o "$SCHEDULER_STDOUT" -e "$SCHEDULER_STDERR" "$PBS_SCRIPT")
if [[ -n "${ATOMNET_WRAPPER_TEST_ROOT:-}" ]]; then
    for path in "$SCHEDULER_STDOUT" "$SCHEDULER_STDERR"; do
        resolved="$(realpath -m "$path")"
        [[ "$resolved" == "$test_root" || "$resolved" == "$test_root/"* ]] || {
            printf 'ERROR: test path escapes ATOMNET_WRAPPER_TEST_ROOT: %s\n' "$path" >&2
            exit 2
        }
    done
fi
printf 'scheduler_stdout=%s\n' "$SCHEDULER_STDOUT"
printf 'scheduler_stderr=%s\n' "$SCHEDULER_STDERR"
printf 'qsub_command='
printf '%q ' "${QSUB_COMMAND[@]}"
printf '\n'

if "$RENDER_ONLY"; then
    exit 0
fi

mkdir -p -m 0750 "$LOG_ROOT" || exit $?

stdout_file="$(mktemp)"
stderr_file="$(mktemp)"
trap 'rm -f "$stdout_file" "$stderr_file"' EXIT
set +e
"${QSUB_COMMAND[@]}" >"$stdout_file" 2>"$stderr_file"
qsub_rc=$?
set -e
qsub_stdout="$(cat "$stdout_file")"
qsub_stderr="$(cat "$stderr_file")"
printf 'job_id=%s\n' "$qsub_stdout"
if [[ -n "$qsub_stderr" ]]; then
    printf 'qsub_stderr=%s\n' "$qsub_stderr"
fi
exit "$qsub_rc"
