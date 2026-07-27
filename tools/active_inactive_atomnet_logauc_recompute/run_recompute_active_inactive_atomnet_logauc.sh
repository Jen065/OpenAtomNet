#!/usr/bin/env bash
# Recompute epoch-5 active+inactive selected50 AtomNet-style adjusted-logAUC.
# Lightweight CPU analysis: reads ~90k prediction rows; no GPU and no training.
set -Eeuo pipefail

SCRIPT="${SCRIPT:-$HOME/recompute_active_inactive_atomnet_logauc.py}"
RUN_ROOT="${RUN_ROOT:-$HOME/AtomNet/jobs/eval_epoch005_oldsmall_inactive_on_frozen_selected50_cpu50_20260715_140350}"
PRED="${PRED:-$RUN_ROOT/reduce/predictions_all.tsv.gz}"
EXISTING_GP="${EXISTING_GP:-$RUN_ROOT/reduce/per_gp_metrics.tsv}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$RUN_ROOT/reduce/atomnet_logauc_recomputed_001_1_${STAMP}}"
LOG="${LOG:-$OUT/run.log}"

mkdir -p "$OUT"

for path in "$SCRIPT" "$PRED" "$EXISTING_GP"; do
    if [[ ! -s "$path" ]]; then
        echo "ERROR: required file is missing or empty: $path" >&2
        exit 2
    fi
done

python "$SCRIPT" \
  --predictions "$PRED" \
  --existing-per-gp "$EXISTING_GP" \
  --out "$OUT" \
  --expected-n 90968 \
  --expected-pos 2700 \
  --expected-neg 88268 \
  --expected-gp 50 \
  --min-fpr 0.001 \
  --self-test \
  2>&1 | tee "$LOG"

echo
echo "=== Files to upload back to ChatGPT ==="
printf '%s\n' \
  "$OUT/active_inactive_global_atomnet_corrected.tsv" \
  "$OUT/active_inactive_per_gp_atomnet_corrected.tsv" \
  "$OUT/existing_metric_definition_audit.tsv" \
  "$OUT/CORRECTED_SUMMARY.txt" \
  "$OUT/RUN_COMPLETE.json"

echo
echo "Create a small upload bundle:"
BUNDLE="$OUT/active_inactive_atomnet_logauc_corrected_outputs.zip"
python - "$OUT" "$BUNDLE" <<'PY'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import sys
out = Path(sys.argv[1])
bundle = Path(sys.argv[2])
names = [
    "active_inactive_global_atomnet_corrected.tsv",
    "active_inactive_per_gp_atomnet_corrected.tsv",
    "existing_metric_definition_audit.tsv",
    "CORRECTED_SUMMARY.txt",
    "RUN_COMPLETE.json",
    "input_audit.json",
    "run.log",
]
with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as zf:
    for name in names:
        path = out / name
        if path.is_file():
            zf.write(path, arcname=name)
print(bundle)
PY

ls -lh "$BUNDLE"
