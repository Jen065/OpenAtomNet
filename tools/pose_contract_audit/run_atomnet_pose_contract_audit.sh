#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUDIT_PY="$SCRIPT_DIR/audit_atomnet_pose_contract.py"

PYTHON_BIN="${PYTHON_BIN:-/rds/general/user/mm3222/home/.venvs/atomnet_py3108_cuda/bin/python}"
VOXELIZER="${VOXELIZER:-/rds/general/user/mm3222/home/AtomNet/docking/scripts/e1_atomtype_plus/e1_voxelize_atomtype_plus.py}"

ROOT="/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet/docking/reports/final_all_scaffoldsafe_active_e1_memmap_20260624"

OLD_ROW_META="${OLD_ROW_META:-$ROOT/old652364_rebuild_e1_memmap_20260628/memmap/old652364_uint8_memmap/row_meta.parquet}"
NEW_ACTIVE_ROW_META="${NEW_ACTIVE_ROW_META:-$ROOT/memmap/final_all_scaffoldsafe_new_active_uint8_addonly_memmap/row_meta.parquet}"
ACTIVE_INACTIVE_ROW_META="${ACTIVE_INACTIVE_ROW_META:-$ROOT/memmap/old652364_plus_new171_plus_inactive181149_uint8_train_memmap/row_meta.parquet}"

NEW_ACTIVE_ORIGIN_CACHE="${NEW_ACTIVE_ORIGIN_CACHE:-/rds/general/user/mm3222/home/AtomNet/docking/reports/chembl37_fullpmd_exact30_reuse_plan_20260622_224606/final_all_scaffoldsafe_active_e1_memmap_20260624/origin_cache/final_all_new_active_merged_origin_cache}"

SAMPLE_PER_SOURCE="${SAMPLE_PER_SOURCE:-1000}"
SEED="${SEED:-20260726}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$HOME/AtomNet/analysis/pose_multimodel_contract_audit_${STAMP}}"
LOG="$OUT/run.log"

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

mkdir -p "$OUT"

for path in \
  "$AUDIT_PY" \
  "$PYTHON_BIN" \
  "$VOXELIZER" \
  "$OLD_ROW_META" \
  "$NEW_ACTIVE_ROW_META" \
  "$ACTIVE_INACTIVE_ROW_META" \
  "$NEW_ACTIVE_ORIGIN_CACHE"
do
  [[ -e "$path" ]] || fail "required path is missing: $path"
done

cat <<EOF
=== AtomNet raw-pose / multi-MODEL voxel contract audit ===
Python:            $PYTHON_BIN
Voxelizer:         $VOXELIZER
Old block:         $OLD_ROW_META
New-active block:  $NEW_ACTIVE_ROW_META
Inactive source:   $ACTIVE_INACTIVE_ROW_META  [filter: source block contains 'inactive']
Origin cache:       $NEW_ACTIVE_ORIGIN_CACHE
Sample per source: $SAMPLE_PER_SOURCE
Output:             $OUT
EOF

"$PYTHON_BIN" - <<'PY' || fail "required Python packages are unavailable"
import numpy
import pandas
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
try:
    import pyarrow
    print("pyarrow", pyarrow.__version__)
except Exception as exc:
    raise SystemExit(f"pyarrow is required for parquet inputs: {exc}")
PY

"$PYTHON_BIN" -m py_compile "$AUDIT_PY"

echo
set +e
"$PYTHON_BIN" "$AUDIT_PY" \
  --voxelizer "$VOXELIZER" \
  --source old="$OLD_ROW_META" \
  --source new_active="$NEW_ACTIVE_ROW_META" \
  --source measured_inactive="$ACTIVE_INACTIVE_ROW_META" \
  --include-regex measured_inactive=inactive \
  --sample-per-source "$SAMPLE_PER_SOURCE" \
  --seed "$SEED" \
  --run-voxel-smoke \
  --voxel-smoke-source new_active \
  --origin-cache-root "$NEW_ACTIVE_ORIGIN_CACHE" \
  --python "$PYTHON_BIN" \
  --out "$OUT" \
  2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
set -e

if [[ $status -ne 0 ]]; then
  echo
  echo "Audit failed. Inspect: $LOG" >&2
  exit "$status"
fi

printf '%s\n' "$OUT" > "$HOME/AtomNet/analysis/LATEST_pose_multimodel_contract_audit.txt"

echo
echo "=== Overall conclusion ==="
cat "$OUT/OVERALL_CONCLUSION.json"

echo
echo "=== Exact path contract ==="
if command -v column >/dev/null 2>&1; then
  column -t -s $'\t' "$OUT/exact_path_contract_summary.tsv"
else
  cat "$OUT/exact_path_contract_summary.tsv"
fi

echo
echo "=== Sampled MODEL-count distributions ==="
if command -v column >/dev/null 2>&1; then
  column -t -s $'\t' "$OUT/pose_model_count_summary.tsv"
else
  cat "$OUT/pose_model_count_summary.tsv"
fi

echo
echo "=== Direct two-row voxel smoke ==="
cat "$OUT/voxel_smoke_result.json"

echo
echo "Main files to upload:"
for name in \
  OVERALL_CONCLUSION.json \
  exact_path_contract_summary.tsv \
  pose_model_count_summary.tsv \
  sampled_pose_file_audit.tsv.gz \
  voxelizer_static_audit.json \
  voxel_smoke_result.json \
  voxelizer_relevant_snippets.txt \
  RUN_COMPLETE.json
do
  echo "  $OUT/$name"
done

RESULT_ZIP="$HOME/atomnet_pose_contract_audit_outputs.zip"
"$PYTHON_BIN" - "$OUT" "$RESULT_ZIP" <<'PY'
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

out = Path(sys.argv[1])
archive = Path(sys.argv[2])
files = [
    "OVERALL_CONCLUSION.json",
    "exact_path_contract_summary.tsv",
    "pose_model_count_summary.tsv",
    "sampled_pose_file_audit.tsv.gz",
    "voxelizer_static_audit.json",
    "voxelizer_relevant_snippets.txt",
    "voxel_smoke_result.json",
    "RUN_COMPLETE.json",
    "source_filter_context.json",
    "run.log",
]
with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zf:
    for name in files:
        path = out / name
        if path.is_file():
            zf.write(path, arcname=name)
    smoke = out / "voxel_smoke"
    if smoke.is_dir():
        for path in smoke.rglob("*.txt"):
            zf.write(path, arcname=str(path.relative_to(out)))
print(archive)
PY

echo
echo "Result ZIP:"
echo "$RESULT_ZIP"
ls -lh "$RESULT_ZIP"

echo
echo "DONE: $OUT"
