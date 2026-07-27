# AtomNet 多 pose / voxelisation contract 审计

这个审计用于验证下面这句话是否与实际文件和代码一致：

> Smina 为每个 protein–ligand pair 生成最多三个 ranked poses；model-ready metadata 指向 raw multi-MODEL PDBQT；E1 voxelizer 不分离 MODEL blocks，而是把 raw 文件中所有 ATOM/HETATM 读入一个 ligand voxel tensor。因此每个 pair 只产生一个 row，但该 row 可能包含最多三个 pose 的联合占据。

## 审计的四层证据

1. **精确 metadata path audit**：扫描完整 `row_meta.parquet`，确认 `_e1_ligand_path_resolved` 是否等于 `dock_raw_path`，而不是 clean pose。
2. **PDBQT sample audit**：每个 source block 随机抽样 raw PDBQT，统计 `MODEL` 数、每个 MODEL 的 atom 数和 total/first atom ratio。
3. **voxelizer static audit**：解析 `e1_voxelize_atomtype_plus.py`，记录 ligand path 优先级，以及读取 `ATOM/HETATM` 的函数是否存在 `MODEL/ENDMDL` 选择逻辑。
4. **direct voxel smoke**：从 new-active block 选择一个三 MODEL 文件，构建 full multi-MODEL 与 first-MODEL-only 两行输入，运行实际 E1 voxelizer，并比较 ligand channels 0–17。若 multi-MODEL tensor 含有 first-only 没有的额外 voxels 且没有丢失 first-model voxels，则直接确认 voxelizer 纳入了后续 MODEL 的原子。

## 三个实验如何映射到 source blocks

- `old`：old block。
- `old + active`：old block + new-active block。
- `old + active + inactive`：old block + new-active block + measured-inactive block。

因此无需重复扫描嵌套数据集的相同行；只需分别审计三个唯一 source blocks。

## 一键运行

将以下两个文件放到同一 HPC 目录：

```text
audit_atomnet_pose_contract.py
run_atomnet_pose_contract_audit.sh
```

然后：

```bash
sed -i 's/\r$//' audit_atomnet_pose_contract.py run_atomnet_pose_contract_audit.sh
chmod 750 audit_atomnet_pose_contract.py run_atomnet_pose_contract_audit.sh
bash run_atomnet_pose_contract_audit.sh
```

默认每个 source 随机检查 1,000 个 raw pose 文件。想先做小型 smoke：

```bash
SAMPLE_PER_SOURCE=100 bash run_atomnet_pose_contract_audit.sh
```

想增强抽样：

```bash
SAMPLE_PER_SOURCE=5000 bash run_atomnet_pose_contract_audit.sh
```

MODEL-count分布仍然是抽样证据；完整metadata path-resolution是全表精确统计。不要在login node打开约一百万个PDBQT做全量文件审计。

## 关键输出

```text
OVERALL_CONCLUSION.json
exact_path_contract_summary.tsv
pose_model_count_summary.tsv
sampled_pose_file_audit.tsv.gz
voxelizer_static_audit.json
voxelizer_relevant_snippets.txt
voxel_smoke_result.json
```

## 如何判断

理想结果：

```text
status = CONFIRMED
exact_all_sources_resolve_to_raw = true
static_voxelizer_supports_all_model_read = true
dynamic_voxel_smoke_confirmed = true
```

并且每个source的：

```text
fraction_used_equals_raw = 1.0
effective_model_count_distribution 主要为 3
median_total_to_first_atom_ratio 接近 3
```

若某个source大量为1 pose或resolved path指向`.dock.clean.pdbqt`，则三组数据的pose representation contract并不完全一致，应作为潜在source artifact继续排查。
