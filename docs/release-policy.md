# Release policy

Public manifests contain normalized, release-relative POSIX paths. Absolute
paths, Windows drive paths, backslashes, and parent traversal are rejected.
Private filesystem locations, credentials, and secrets are prohibited.

Materialisation defaults to dry-run, is bounded by an explicit row limit, and
never overwrites without `--force`. Existing timestamped runs and code snapshots
remain immutable. Missing or inconsistent inputs are fatal; failures and
exclusions are reported rather than dropped.

A release report records stable IDs, exact denominators, label and provenance
counts, failures, exclusions, resolved configuration, seed where applicable,
environment metadata, source hash, and material-input manifest hash. Full arrays
are optional. Generated data and large artifacts do not belong in source control.
