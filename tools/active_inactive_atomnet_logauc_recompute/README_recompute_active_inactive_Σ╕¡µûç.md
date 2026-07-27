# Active+inactive selected50 adjusted-logAUC 统一重算

本代码从 epoch-5 `predictions_all.tsv.gz` 的 `gp / y_true / score_active` 原始逐行数据重新计算指标，不读取旧 reducer 已生成的 adjusted-logAUC 作为结果。

## 统一 metric definition

- ROC 按 GP 单独计算；
- FPR 范围：`0.001` 到 `1.0`；
- 在 10,000 个 log-spaced FPR 点上对 TPR 做线性插值；
- `logAUC = area(TPR versus log10(FPR)) / 3`；
- 同一数值网格上的 random area：`0.1446200682256393`；
- `adjusted-logAUC = logAUC - 0.1446200682256393`；
- 不再除以 `1 - random_area`。

## HPC 一键运行

```bash
cd "$HOME"
unzip -o active_inactive_atomnet_logauc_recompute_bundle.zip
sed -i 's/\r$//' recompute_active_inactive_atomnet_logauc.py run_recompute_active_inactive_atomnet_logauc.sh
chmod 750 recompute_active_inactive_atomnet_logauc.py run_recompute_active_inactive_atomnet_logauc.sh
bash "$HOME/run_recompute_active_inactive_atomnet_logauc.sh"
```

默认输入：

```text
$HOME/AtomNet/jobs/eval_epoch005_oldsmall_inactive_on_frozen_selected50_cpu50_20260715_140350/reduce/predictions_all.tsv.gz
```

默认检查：

```text
n=90,968; positives=2,700; negatives=88,268; GP=50
```

## 输出

脚本会在 epoch-5 run 的 `reduce/atomnet_logauc_recomputed_001_1_<timestamp>/` 下生成：

```text
active_inactive_global_atomnet_corrected.tsv
active_inactive_per_gp_atomnet_corrected.tsv
existing_metric_definition_audit.tsv
CORRECTED_SUMMARY.txt
RUN_COMPLETE.json
input_audit.json
run.log
active_inactive_atomnet_logauc_corrected_outputs.zip
```

请把最后一个小 ZIP 上传回 ChatGPT，以便更新三条件统计、threshold counts、paired adjusted-logAUC analysis 和最终 3–4 页 Word 报告。
