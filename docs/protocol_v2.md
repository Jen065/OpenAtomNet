# AtomNet Evaluation Protocol V2

Protocol V2 is the required protocol for all current and future comparisons in
this repository.

## Experimental conditions

The three experiments differ only in training data composition:

1. **Old training** + deeper AtomNet-like model
2. **Old + Active** + deeper AtomNet-like model
3. **Old + Active + Inactive** + deeper AtomNet-like model

Architecture, evaluation pipeline, metric implementation, and test definition
are identical. The unified deeper architecture controls model capacity so that
comparisons isolate the effect of training data.

## Protocol evolution

| Component | Historical protocol | Protocol V2 |
|---|---|---|
| Architecture | Old and Old + Active + Inactive used a small model; Old + Active used a deeper model | All three conditions use the same deeper AtomNet-like model |
| Comparison isolated | Training data and architecture were confounded | Training data composition only |
| Evaluation input | The filtered subset could be evaluated directly | Complete selected50 is always evaluated first |
| Subset construction | Filtering was part of the historical evaluation path | `reduce_reconstructed_subset.py` deterministically reconstructs the frozen subset from complete predictions |
| Test membership | Historical handling did not define the V2 immutable reduction contract | Frozen 87,233-row membership is immutable |
| adjusted-logAUC range | FPR `0.001–0.1` | FPR `0.001–1.0` on a base-10 log-FPR grid |
| adjusted-logAUC formula | `(logAUC - random) / (1 - random)` | `logAUC - random_logAUC`, with random baseline `0.14462006` |
| Reproducibility | Historical artifacts are retained for comparison | Deterministic reduction and SHA256-tracked evaluation are required |

Historical results remain available for provenance, but they must not be mixed
with Protocol V2 results in new comparisons.

## Evaluation workflow

Every future model must follow this exact workflow:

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

The complete selected50 set is always evaluated first. Final metrics must never
be produced by directly evaluating a pre-filtered input.

Reduction is deterministic. The reducer reconstructs the frozen subset from the
complete predictions, and the evaluation inputs and outputs are tracked with
SHA256 hashes. All experiments use the same reducer, frozen membership, metric
implementation, and evaluation sequence.

## Immutable test definition

| Evaluation stage | Rows | Positives | Negatives |
|---|---:|---:|---:|
| Complete selected50 | 90,968 | 2,700 | 88,268 |
| Frozen paper-consistent subset | 87,233 | 2,203 | 85,030 |

The reducer is the only transition between these two definitions. Frozen-subset
row membership is immutable. Future models must never redefine, resample,
repair, or otherwise change test membership.

## Paper-consistent adjusted-logAUC

The Protocol V2 implementation uses:

- FPR range `0.001–1.0`;
- a base-10 log-FPR grid;
- random baseline `0.14462006`;
- `adjusted-logAUC = logAUC − random_logAUC`.

The historical implementation used FPR `0.001–0.1` and normalized with
`(logAUC - random) / (1 - random)`. It is retained only for historical
comparison and must not be used for new comparisons.

## Official reference performance

| Metric | Reference value |
|---|---:|
| Mean AUC | 0.77110842 |
| Median AUC | 0.78844060 |
| Mean adjusted-logAUC | 0.37518512 |
| Median adjusted-logAUC | 0.30911723 |

The value `0.381456744` belongs to the legacy adjusted-logAUC implementation and
must not be used for new comparisons.

## Reproducibility requirements

Protocol V2 requires:

- the unified deeper architecture in all three experiments;
- validation-only checkpoint selection;
- inference over all 90,968 complete selected50 rows;
- deterministic reduction to the frozen 87,233-row subset;
- immutable subset membership;
- the corrected paper-consistent metric;
- SHA256-tracked evaluation inputs and outputs;
- identical evaluation across all experiments.

## Remaining limitation

The frozen subset remains an **"AtomNet-paper-aligned post-hoc diagnostic
subset"** and is **not an unbiased benchmark**. Protocol V2 makes comparisons
internally consistent and reproducible; it does not remove the selection bias
inherent in the subset's construction.
