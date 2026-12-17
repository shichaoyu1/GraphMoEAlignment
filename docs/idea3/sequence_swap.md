# 三队列固定序列子集与本人 MRI 交换

在仓库根目录运行 `bash scripts/run_idea3_sequence_swap_autodl.sh`，脚本自动进入后台。加 `--smoke` 仅使用第 0 折和 100 次重抽。每次独立写入 `output/idea3_sequence_swap/run_*/`，可通过 run.log 跟踪，summary.json 最后生成。

| 可覆盖的环境变量 | 默认位置与用途 |
|---|---|
| IDEA3_SEQUENCE_SOURCE | output/idea3_sequence/run_20261217_103611_7VTr7f，读取 summary.json、oof_predictions.csv、五个 fold*_shared.pt 和可用的 cache |
| IDEA3_METADATA | /root/autodl-tmp/dataset/UTSW_Glioma_Metadata-2-1.tsv，用来核对报告、参考等级和五折划分 |
| IDEA3_DATA_ROOT | /root/autodl-tmp/dataset/UTSW-Glioma，缺少缓存时从原图生成所需患者的固定视野输入 |
| IDEA3_SEQUENCE_INPUTS | output/sequence_external_v1.npz，也会查找 output/idea3_sequence_external/ 下的同名包 |
| IDEA3_SEQUENCE_REFERENCE | output/idea3_sequence_external/run_20261217_151657_vUPigy，若有 summary.json 和两队列 pair_predictions.csv，核对来源和四个固定对照的所有概率。显式指定此变量时要求文件齐全 |

## 推理与统计

- 四位掩码为 T1、T1ce、T2、FLAIR，位值 1、2、4、8。0 为仅报告，12 为 T2+FLAIR，15 为全部。对所有子集固定受者报告、参考等级和允许集，逐一换入供体的同一子集。检查仅报告不受供体影响、投影前 Grade 4 概率固定、投影后禁止概率为零。
- UTSW 58 人使用各自折外模型与同折供体，共 616 个有向交换，每一折回放原有全部 16 列本人预测。WAW 23 人、TCGA 13 人分别在队列内交换 506 和 156 对。外部先按患者和供体平均五折概率，再计算 Brier。回放容差为 1e-5。
- 主分析使用原始概率。外部敏感性逐子集固定 UTSW 折外拟合的 logit 截距。TCGA 同时复核限同取材点交换与去除 DU-8164 的受者和供体两种情况。每名患者先平均供体损失，再减本人损失，正值代表本人匹配优势。按患者配对重抽 10,000 次，UTSW 按折分层，同取材点分析按点分层，区间以当前模型和供体池为条件。
- 每个预算取同样大小的全部子集，逐患者等权平均损失和匹配优势。相邻预算的 Brier 改善为前一预算减当前预算，匹配改善为当前减前一预算。各子集也提供相对报告、全四条的配对差值与分级误差。子集探索涉及多重比较，区间为逐项区间。
- sequence_curves.png 展示原始预测的三组关系。圆点代表组合，折线和置信带代表同一预算的均匀随机策略。成本为模型使用的不同序列数。

## 复算

summary.json 汇总估计、区间、回放误差和来源哈希。results.md 提供可读表格。每个队列的 checkpoints.csv 保存每个模型的全部 16 列，pair_predictions.csv 保存最终原始概率和标签，patient_results.csv 保存逐患者统计。仅下载汇总和曲线即可查看趋势，复核时另取三份 patient_results.csv。
