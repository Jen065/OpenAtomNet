# Synthetic example

`synthetic_target` is a two-row, invented fixture containing no scientific
artifacts. Its tiny text files exist only to exercise path and completeness
checks. It must not be used for scientific evaluation.

Run a bounded, manifest-aware dry-run from the repository root:

```console
PYTHONPATH=src python3.11 -m atomnet_release.cli materialise \
  --source examples/synthetic_target/rows.jsonl \
  --output /tmp/atomnet-synthetic-preflight \
  --target SYNTHETIC_TARGET \
  --max-rows 2 \
  --private-source-root examples/synthetic_target
```

The command examines and selects two rows, validates their public contracts,
checks only their directly referenced receptor and docked-pose files, and prints
a JSON report. It does not create `/tmp/atomnet-synthetic-preflight` or copy any
files.
