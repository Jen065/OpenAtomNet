# AtomNet Working Rules

## Scope and intent

- `/rds/general/user/mm3222/home/AtomNet` is the authoritative AtomNet source
  tree. Maintained code, reusable scripts, documentation, and configuration
  belong there.
- `/rds/general/ephemeral/user/mm3222/ephemeral/AtomNet` is the workspace for
  datasets, run outputs, staging, checkpoints, large intermediate artifacts, and
  immutable snapshots. Do not treat it as an alternative source tree.
- Treat AtomNet as an HPC research project containing expensive workflows and
  scientifically sensitive evaluation artifacts.
- Make the smallest change that satisfies the request. Do not reformat, rename,
  relocate, or clean up unrelated files.
- Preserve reproducibility: record assumptions, keep commands deterministic where
  practical, and do not silently change data-selection or evaluation semantics.

## Evaluation invariants

- The selected50 evaluation set is frozen. Do not add, remove, replace, relabel,
  reorder, resample, filter, repair, or otherwise mutate its examples.
- Never use selected50, or any other held-out test result, to select a checkpoint,
  architecture, model variant, random seed, decision threshold, calibration
  method, hyperparameter, preprocessing choice, or training procedure.
- Select checkpoints using internal validation data and a metric fixed before
  inspecting test results. Test data is for final evaluation only.
- Before any paired comparison, verify exact one-to-one alignment of `row_i`, GP,
  and `y`. Reject duplicates, omissions, reordering mismatches, or label
  disagreements; do not align rows by position alone.
- PMDs are property-matched computational decoys, not experimentally measured
  inactives. Keep PMD and measured-inactive provenance and labels distinct in
  data construction, analysis, metrics, and reporting.
- CNN scores, Smina scores, and docking poses are computational hypotheses. They
  are not experimental measurements of binding affinity and must not be reported
  or interpreted as measured affinity.

## Data and artifact safety

- Treat datasets, docking inputs and results, model checkpoints, databases,
  memmaps, archives, reports, and experiment outputs as generated or externally
  sourced artifacts unless the task explicitly says otherwise.
- Do not edit, delete, regenerate, or overwrite those artifacts without explicit
  user authorization.
- Never use destructive recursive commands on broad paths. Resolve and inspect
  exact targets first.
- Existing timestamped run directories and every existing `code_snapshot`
  directory are immutable. Never edit, overwrite, refresh, or reuse them for new
  output. Create a new timestamped run or snapshot for new work.
- Do not add large data or generated outputs to version control. Keep ignore rules
  narrow and path-specific; do not blanket-ignore scientific file extensions that
  may also be used for small fixtures or curated inputs.
- `docking/scripts/**` is source and must remain trackable. Other content under
  `docking/` is data, staging material, scheduler material, logs, or output and
  should remain ignored unless the user explicitly changes that policy.

## HPC and jobs

- Do not submit, cancel, alter, or resubmit scheduler jobs unless the user
  explicitly requests it.
- Reading job scripts, queue-independent logs, and existing results for diagnosis
  is allowed. Prefer local, lightweight validation.
- Never run compute-heavy training, docking, voxelization, database-building, or
  full-dataset workflows on a login node. Use an appropriate scheduled compute
  node when such work is explicitly authorized.
- Do not change scheduler state from a login node unless the user explicitly
  requests that exact submission, cancellation, or alteration.
- If job submission is requested, inspect the script and its paths, resources,
  environment, and output locations before submission. Report the resulting job
  identifier.

## Code changes

- Follow the existing layout and conventions. Prefer extending existing scripts
  over duplicating workflows.
- Apart from the two canonical AtomNet roots documented above, keep paths
  configurable; do not introduce other user-specific absolute paths,
  credentials, tokens, or secrets.
- Preserve established dataset splits, seeds, target mappings, pose conventions,
  and metric definitions unless changing them is the stated goal.
- Fail clearly on missing or inconsistent inputs. Avoid silently skipping records
  or substituting fallback data in scientific workflows.
- Add or update focused tests or lightweight checks when practical. Do not launch
  cluster work merely to validate a code change.

## Validation and reporting

- Start with syntax checks, unit tests, dry runs, or tiny representative samples.
- Clearly distinguish checks actually run from checks that require HPC resources
  or unavailable data.
- For datasets, runs, and comparisons, report stable example/run IDs, exact
  denominators, failure and exclusion counts, resolved configurations, random
  seeds, relevant environment metadata, and hashes of source code and material
  input manifests.
- Report and verify the exact `row_i`/GP/`y` alignment used for paired results,
  including counts before and after alignment and every failure or exclusion.
- Report changed files, validation performed, and any remaining risks or manual
  steps. Never claim a job or full workflow succeeded unless its outputs were
  inspected.

## Version-control hygiene

- Do not initialize, rewrite, clean, or otherwise alter repository history unless
  explicitly requested.
- Do not commit, push, or open a pull request unless explicitly requested.
- Preserve unrelated user changes and untracked work.
