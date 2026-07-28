# Dataset contract

Every dataset has `dataset_metadata.json` and a newline-delimited `rows.jsonl`.
Rows are never silently discarded. Declared and observed row and label counts
must agree exactly.

## Identity and alignment

The canonical public identity and label fields are `release_row_id`,
`source_row_id`, `pair_id`, `compound_id`, `target_id`, `gp`, and
`activity_label`. `release_row_id` is a deterministic SHA-256-derived ID over
exactly `dataset_id`, `source_block`, and `source_row_id`; `source_row_id` remains
present separately. Collisions between non-identical rows are rejected.

Input adapters may map source-only fields such as `row_i` to `source_row_id` and
`label` (or `y`) to `activity_label`. `row_i` and `label` are not canonical public
manifest names. Before paired comparison, verify an exact one-to-one match on
`source_row_id`, `gp`, and `activity_label`, rejecting duplicates, omissions,
reorder mismatches, and label disagreement. Position alone is never an alignment
key.

## Labels and negative provenance

A negative row has exactly one `negative_source`:

- `pmd`: property-matched computational decoy, not a measured inactive.
- `measured_inactive`: experimentally measured inactive.
- `unknown_negative_source`: negative provenance is not known.

Positive rows use `not_applicable_active`, never null. Negative rows cannot use
`not_applicable_active`. Reports must keep PMDs and measured inactives separate.

## Quality-control status

Every row declares `pose_qc_status` and `voxelisation_qc_status` independently.
Each uses exactly `pass`, `fail`, `unresolved`, or `not_applicable`. Missing
values are invalid, and file existence never implies `pass`.

## Frozen datasets

| Dataset | Rows | Positive | Negative | Scope |
| --- | ---: | ---: | ---: | --- |
| `fixed_selected50` | 90,968 | 2,700 | 88,268 | 50 GP; post-hoc paper-aligned diagnostic subset |
| `old_training` | 652,364 | 21,044 | 631,320 | historical training data |
| `active_inactive_expanded` | 1,004,804 | 192,335 | 812,469 | expanded training data |

`fixed_selected50` is frozen and is not an unbiased external benchmark. It must
not be changed or used for model, checkpoint, seed, threshold, calibration,
preprocessing, or hyperparameter selection. Its metadata must explicitly set
`is_post_hoc_diagnostic` to true and `is_unbiased_external_benchmark` to false.

Runtime validation directly enforces this repository's declared public
contracts. It does not claim to implement general JSON Schema Draft validation.
