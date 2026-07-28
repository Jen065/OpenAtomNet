# Pose and voxel contract

Allowed pose policies are:

- `all_models_occupancy_union`: parse every `ATOM` and `HETATM` record from the raw
  PDBQT without MODEL-aware separation and combine retained poses into one binary
  occupancy tensor.
- `top1_only`: retain only the top-ranked pose.
- `single_effective_model`: the source contains one effective pose model.
- `unknown`: available provenance cannot establish the aggregation behavior.

The main 36-channel AtomNet datasets use `all_models_occupancy_union`: voxelisation
selected the raw docked PDBQT and parsed all atom records without MODEL-aware
separation, so multiple retained Smina poses became one binary occupancy tensor.
Selected50 contains source-specific `top1_only` rescue exceptions. The exception
must be identified per row and must never be inferred from the target name.

The reference grid has 36 channels. Full voxel arrays are optional public
artifacts. When absent, the manifest must retain enough declared lineage to
reproduce or audit the transformation. Docking poses and occupancy tensors are
computational hypotheses, not experimental structural observations.
