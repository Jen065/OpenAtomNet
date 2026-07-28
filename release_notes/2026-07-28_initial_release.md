# AtomNet Public Release — Initial Tooling Milestone

Date: 2026-07-28

## Git provenance

- Branch: `docs/public-dataset-release`
- Commit: `65cb18ea4c4129639235e6d38006c951e5527746`
- Commit short ID: `65cb18e`
- Commit message: `Add AtomNet public release contracts and tooling`

## Milestone summary

This commit establishes the initial public-release contracts, documentation,
schemas, validation utilities, synthetic fixtures, and bounded preflight
tooling for the AtomNet dataset release.

No real research dataset was copied, packaged, modified, or published as part
of this milestone.

## Review status

The implementation underwent a pre-commit Codex review focused on:

- scientific contract consistency;
- score and checkpoint lineage;
- pose and voxel semantics;
- manifest identity and stable IDs;
- schema/runtime validation parity;
- privacy and public-path safety;
- bounded dry-run behavior;
- synthetic regression coverage.

The final implementation verdict was:

`READY_FOR_FIRST_COMMIT`

## Privacy cleanup

The following internal research tools were removed from the public-release
branch because they contained private HPC paths, usernames, environment paths,
and timestamped internal run identifiers:

- `tools/pose_contract_audit/`
- `tools/active_inactive_atomnet_logauc_recompute/`

These removals apply only to the public-release branch. The internal research
history remains available in the original research repository and Git history.

## Frozen public vocabularies

### Pose aggregation policy

- `all_models_occupancy_union`
- `top1_only`
- `single_effective_model`
- `unknown`

### Negative source

- `not_applicable_active`
- `pmd`
- `measured_inactive`
- `unknown_negative_source`

### Score status

- `verified_release_score`
- `sensitivity_only`
- `historical_only`
- `unavailable`
- `rejected_legacy_score`

### QC status

- `pass`
- `fail`
- `unresolved`
- `not_applicable`

## Frozen dataset inventories

### Fixed selected50 test set

- Dataset ID: `fixed_selected50`
- Rows: 90,968
- Positives: 2,700
- Negatives: 88,268
- Targets: 50

The selected50 set is a frozen, post-hoc, AtomNet-paper-aligned diagnostic
subset. It is not an unbiased external benchmark.

### Old training set

- Dataset ID: `old_training`
- Rows: 652,364
- Positives: 21,044
- Negatives: 631,320

### Active+inactive expanded training set

- Dataset ID: `active_inactive_expanded`
- Rows: 1,004,804
- Positives: 192,335
- Negatives: 812,469

## Frozen score lineage

### Active-only epoch 7

- Model variant: deeper AtomNet-like architecture
- Status: `verified_release_score`
- Mean AUC: 0.642432271756
- Mean adjusted-logAUC: 0.122907484775

### Active+inactive epoch 5

- Model variant: smaller AtomNet-like architecture
- Checkpoint role: designated all-row checkpoint
- Status: `verified_release_score`
- Mean AUC: 0.657286973286
- Mean adjusted-logAUC: 0.143765336516

### Active+inactive epoch 2

- Model variant: smaller AtomNet-like architecture
- Checkpoint role: validation-best sensitivity checkpoint
- Status: `sensitivity_only`
- Mean AUC: 0.634548674183
- Mean adjusted-logAUC: 0.131236801702

### Historical old epoch 17

- Model variant: smaller AtomNet-like architecture
- Status: `historical_only`
- Historical mean AUC: 0.7711
- Historical mean adjusted-logAUC: 0.3798
- Exact checkpoint: unavailable

## Interpretation boundary

The historical old, active-only, and active+inactive conditions are not a
strict data-only ablation.

They differ in training-data composition and also in model architecture and/or
checkpoint protocol. Performance differences therefore must not be attributed
solely to the added training data.

The selected50 test set was not used to select the released checkpoints.

## Pose and voxel contract

The standard multi-model PDBQT workflow uses:

`all_models_occupancy_union`

All retained models are voxelised into a shared binary occupancy
representation. MODEL identity is not preserved after occupancy union.

Per-row exceptions such as `top1_only` must be recorded explicitly in the
manifest.

Full voxel arrays are optional reproducible intermediates and are not required
for the initial public archive.

## Validation status

The following lightweight checks passed before the commit:

- Python compile check;
- CLI help;
- synthetic package validation;
- synthetic completeness audit;
- bounded manifest-aware dry-run;
- no-output dry-run check;
- runtime/schema consistency harness;
- private-path scan;
- `git diff --check`.

The pytest-formatted test suite was not run because pytest was unavailable in
the checked Python environment. No package was installed to change that
environment.

## Known limitation of bounded preflight

The bounded preflight stops after the requested number of matching rows.

It validates the rows examined within that prefix, but it does not establish
full-manifest uniqueness, completeness, or validity. A separate full-manifest
audit will be required before public packaging.

## Next milestone

Prepare a small, explicit, single-target real-data manifest and run:

1. bounded manifest validation;
2. direct selected-file existence checks;
3. provenance and QC review;
4. a release-preview report without copying files.

No full selected50 materialisation or large-scale packaging should begin until
that bounded real-data preflight passes.
