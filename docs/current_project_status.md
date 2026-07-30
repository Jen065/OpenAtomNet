# Current Project Status

Protocol V2 is the current official AtomNet evaluation protocol. All future
experiments and model comparisons must use Protocol V2. The complete
specification is in [protocol_v2.md](protocol_v2.md).

## Current experimental design

The three experiments differ only in training data composition:

1. **Old training** + deeper AtomNet-like model
2. **Old + Active** + deeper AtomNet-like model
3. **Old + Active + Inactive** + deeper AtomNet-like model

Architecture, evaluation pipeline, metric implementation, and test definition
are identical across all three conditions. Architecture is controlled so that
comparisons isolate training-data effects.

## Current evaluation workflow

Every model must use the following sequence:

```text
Train
  ↓
Validation checkpoint selection
  ↓
Evaluate complete selected50 (90,968 rows)
  ↓
predictions.tsv.gz
  ↓
reduce_reconstructed_subset.py
  ↓
Frozen paper-consistent subset (87,233 rows)
  ↓
Compute final metrics
```

Complete selected50 contains 2,700 positives and 88,268 negatives. The
deterministically reconstructed frozen subset contains 2,203 positives and
85,030 negatives. Its row membership is immutable: future experiments must
never redefine test membership or evaluate a separately filtered input in
place of the required complete-set inference and reduction.

Evaluation inputs and outputs are SHA256 tracked. The same reduction, frozen
membership, metric implementation, and evaluation sequence apply to every
experiment.

## Current metric

The paper-consistent adjusted-logAUC implementation uses:

- FPR range `0.001–1.0`;
- a base-10 log-FPR grid;
- random baseline `0.14462006`;
- `adjusted-logAUC = logAUC − random_logAUC`.

The historical FPR `0.001–0.1` normalized implementation is retained only for
historical comparison. Its value `0.381456744` must not be used for new
comparisons.

## Current official reference metrics

| Metric | Reference value |
|---|---:|
| Mean AUC | 0.77110842 |
| Median AUC | 0.78844060 |
| Mean adjusted-logAUC | 0.37518512 |
| Median adjusted-logAUC | 0.30911723 |

## Required status for future work

Protocol V2 is mandatory for all future experiments. A result is not an
officially comparable current result unless it uses the unified deeper
architecture, validation-only checkpoint selection, complete selected50
inference, deterministic reduction to the immutable frozen subset, the
paper-consistent metric, and SHA256-tracked evaluation.

The frozen subset remains an **"AtomNet-paper-aligned post-hoc diagnostic
subset"** and is **not an unbiased benchmark**.
