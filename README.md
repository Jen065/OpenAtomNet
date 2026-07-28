# AtomNet Public Release

This repository defines AtomNet Public Release Specification v1.0: machine-readable
contracts, validation tools, and a wholly synthetic example. It contains no real
receptors, ligands, docking poses, voxels, checkpoints, or predictions.

The frozen dataset inventories are:

- `fixed_selected50`: 90,968 rows; 2,700 positives; 88,268 negatives; 50 GP.
- `old_training`: 652,364 rows; 21,044 positives; 631,320 negatives.
- `active_inactive_expanded`: 1,004,804 rows; 192,335 positives; 812,469 negatives.

Selected50 is a frozen, post-hoc, AtomNet-paper-aligned diagnostic subset, not an
unbiased external benchmark. It must not be used for model or checkpoint
selection. The verified release results are active-only epoch 7 (mean AUC
0.642432271756; mean adjusted-logAUC 0.122907484775) and active+inactive epoch 5
(mean AUC 0.657286973286; mean adjusted-logAUC 0.143765336516). The old epoch-17
result is historical only because its exact checkpoint is unavailable.

The historical old, active-only, and active+inactive conditions are not a
strict data-only ablation. They differ in model architecture and/or checkpoint
protocol as well as training-data composition, so score differences must not be
attributed solely to added training data. Active-only used the deeper
AtomNet-like architecture; old historical and active+inactive used the smaller
AtomNet-like architecture. Active+inactive epoch 5 is the designated all-row
checkpoint, while epoch 2 is the validation-best sensitivity checkpoint.
Selected50 was not used to select the released checkpoints.

For the main 36-channel data, raw multi-model voxel behavior is
`all_models_occupancy_union`: all `ATOM`/`HETATM` records were parsed without
MODEL-aware separation into one binary occupancy tensor. Selected50 contains
row- and source-specific `top1_only` rescue exceptions.

PMDs are property-matched computational decoys and remain distinct from measured
inactives. Smina affinity is normally negative; a ranking score may be defined as
`-affinity`. Affinity, negated ranking score, and their sign conventions must not
be conflated. Docking and OpenAtomNet scores are computational predictions, not
measured affinity, efficacy, or safety.

Rows declare `pose_qc_status` and `voxelisation_qc_status` independently using
exactly `pass`, `fail`, `unresolved`, or `not_applicable`. Missing QC values are
invalid, and file existence does not imply a passing status.

Full voxel arrays are optional reproducible intermediate artifacts. The final
release is organized by target using prepared receptors, exact docked input
files, row manifests, scores, and provenance.

## Quick start

Python 3.10 or newer is required. From a source checkout:

```console
PYTHONPATH=src python -m atomnet_release.cli validate examples/synthetic_target
PYTHONPATH=src python -m atomnet_release.cli audit-completeness examples/synthetic_target
```

Materialisation preflight is dry-run by default and requires an explicit regular
manifest file plus a positive row bound. Supported formats are `.jsonl`, `.tsv`,
and `.tsv.gz`. Rows are read sequentially and processing stops as soon as the
requested number of matching rows has been selected; directories are rejected
and never recursively scanned.

```console
PYTHONPATH=src python3.11 -m atomnet_release.cli materialise \
  --source examples/synthetic_target/rows.jsonl \
  --output /tmp/atomnet-synthetic-preflight \
  --target SYNTHETIC_TARGET --max-rows 2 \
  --private-source-root examples/synthetic_target
```

The default preflight validates every examined public row but does not copy,
link, hash, create the output directory, or require referenced files to exist
beside the manifest. With `--private-source-root`, only referenced receptor and
docked-pose files for selected rows receive direct, non-recursive existence
checks. `unknown_negative_source` or an `unknown` pose policy contributes one to
the per-row unresolved-provenance count.

Use `--report report.json` to write only the small JSON summary. Its parent is
the only directory the command may create, and an existing report requires
`--force`. Full `--execute` materialisation remains unavailable.

Runtime validation directly enforces this repository's public row, dataset,
model-card, and completeness-report contracts without claiming general JSON
Schema Draft support.

See [dataset-contract.md](docs/dataset-contract.md),
[pose-and-voxel-contract.md](docs/pose-and-voxel-contract.md), and
[release-policy.md](docs/release-policy.md) before preparing data.
