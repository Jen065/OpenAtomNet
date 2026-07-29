# TNK2 bounded real-data preflight

Date: 2026-07-29

## Scope

Dataset: `fixed_selected50`

Target: `TNK2`

Rows selected: 10

This was a bounded, read-only preflight. It did not materialise or copy a
release package.

## Result

- Rows examined: 10
- Rows selected: 10
- Validation failures: 0
- Referenced receptor files: 10
- Missing receptor files: 0
- Referenced docked-pose files: 10
- Missing docked-pose files: 0

## Interpretation

The selected TNK2 rows satisfy the public row contract and their referenced
receptor and docked-pose files are directly accessible under the configured
private source root.

This result applies only to the bounded 10-row prefix. It is not a
full-target or full-selected50 completeness, uniqueness, provenance, or QC
audit.

The manifest currently records pose and voxelisation QC conservatively as
`unresolved`; file existence alone was not interpreted as QC pass.

## Code provenance

Release tooling commit:

`1ce34a8`
