# Score lineage

Smina and OpenAtomNet scores are computational outputs, never measured binding
affinities. Public results carry one of: `verified_release_score`,
`sensitivity_only`, `historical_only`, `unavailable`, or
`rejected_legacy_score`.

| Variant | Epoch | Status | Mean AUC | Mean adjusted-logAUC |
| --- | ---: | --- | ---: | ---: |
| `active_only_epoch7_deep` | 7 | `verified_release_score` | 0.642432271756 | 0.122907484775 |
| `active_inactive_epoch5_small` | 5 | `verified_release_score` | 0.657286973286 | 0.143765336516 |
| `active_inactive_epoch2_valbest_small` | 2 | `sensitivity_only` | 0.634548674183 | 0.131236801702 |
| `old_epoch17_small` | 17 | `historical_only` | 0.7711 | 0.3798 |
| historical active-only 0.490 | — | `rejected_legacy_score` | 0.490 | — |

The historical old, active-only, and active+inactive conditions are not a
strict data-only ablation. They differ in model architecture and/or checkpoint
protocol as well as training-data composition, so score differences must not be
attributed solely to added training data. Active-only used the deeper
AtomNet-like architecture; old historical and active+inactive used the smaller
AtomNet-like architecture.

Epoch 5 was the designated all-row checkpoint; it was not the validation-best
checkpoint. Epoch 2 was selected by maximum internal validation AUC 0.948929 and
is retained only as a sensitivity result. The exact original epoch-17 checkpoint
is unavailable: its checkpoint and prediction SHA-256 values are null, so the
historical result is not fully reproducible.

The historical active-only 0.490 result must never be accepted as verified. The
selected50 manifest `pred_prob` field likewise must not be accepted as a verified
release score.
Only internal validation data and a metric fixed before test inspection may
select checkpoints. Selected50 was not used to select the released checkpoints.
