# Idea 3 · 固定序列的跨队列复核

## 问题和判断

在分子证据限定 Grade 2 或 3 的患者中，检验固定 T2+FLAIR 是否保留本人匹配优势，同时估计相对仅报告和全四序列的预测差距。UTSW 上已经看过 16 个子集，WAW 和 TCGA 也参与过旧协议的分析。这一轮属于锁定策略后的迁移复核。

- 分队列报告原始五折平均概率下的二分类 Brier。主要看 T2+FLAIR 的供体减本人 Brier、仅报告减 T2+FLAIR 的本人 Brier，以及 T2+FLAIR 减全四条的本人 Brier。正值分别偏向本人 MRI、双序列和全四条。
- 同时列 T2 单条和原自适应策略。T2+FLAIR 和全四条的差值区间包含零不能证明等效。未预设非劣界值，不自动给出通过结论。
- 只有本人匹配优势和相对报告的增益方向均稳定，且校准与分等级检查未暴露明显反向结果，才值得扩大样本。不能根据这轮结果重选子集或重新拟合外部队列。
- 每个模型单独看 Grade 2 和 Grade 3 的本人误差。校准敏感性在 UTSW 58 名折外患者上为每个方法拟合一个 logit 截距，使校准后平均概率等于训练来源的 Grade 3 占比。固定截距施加到外部五折平均概率，报告原始与校准后的结果。该操作只校正整体偏移，无法消除中心差异。

## 输入与推理

本地使用 WAW v3 原始临床表和术前配准影像、BraTS 2021 Training 原始 TAR 及已核验的 TCGA-LGG 13 人包。后者仅提供名单、证据映射和原始文件哈希，旧裁剪图像不进入输入。核对四序列网格为 240 × 240 × 155 的 UTSW 配准网格。沿用逐序列归一化与整幅池化至 64³ 的固定视野。无需分割文件。输入包包含患者数据，仅在许可的计算环境间转移，不提交 Git。

    python scripts/run_idea3_module.py glioma.data.idea3_sequence_external --waw WAW_V3_FOLDER --brats BraTS2021_Training_Data.tar --tcga tcga_lgg_13_inputs.zip --output output/sequence_external_v1.npz

服务器把输入包放在仓库的 output 目录。默认训练归档为 output/idea3_sequence/run_20261217_103611_7VTr7f，包含 summary.json、oof_predictions.csv 和 fold0_shared.pt 至 fold4_shared.pt。可用 IDEA3_SEQUENCE_SOURCE、IDEA3_SEQUENCE_INPUTS 覆盖。无需专用四序列权重或训练缓存。

    bash scripts/run_idea3_sequence_external_autodl.sh

脚本在 output/idea3_sequence_external/run_*/ 下创建独立日志和结果。可选 --smoke 仅执行首个检查点和 100 次重抽。正式使用 5 个冻结的共享检查点，逐对先平均投影后概率，再计算损失。原策略分别按各折首条与自适应第二条推理，集成可能共用到 2 至 4 条不同序列，按并集记录成本。输入缓存只为加快多种反事实计算，读取成本不代表真实采集时间。

按队列固定报告和参考等级，每人读本人和同队列所有其他供体的 MRI，WAW 为 23 人、506 对，TCGA 为 13 人、156 对。自适应策略在更换 MRI 后重新选第二条。逐例平均供体损失后减本人损失，患者等权。按患者配对重抽 10,000 次，区间以固定模型及供体池为条件。TCGA 另限同取材点并按取材点分层重抽（12 人、60 对），以及同时移除 DU-8164 的受者和供体身份（12 人、132 对）。

## 核验和产物

校验 UTSW 原始选路可回放、外部本人逐步读取与全子集枚举一致、报告基线不随供体变化、投影前 Grade 4 概率固定、投影后 Grade 4 概率不超过 1e-6。各中心独立生成 checkpoints.csv、pair_predictions.csv 和 patient_results.csv。结果总表为 results.md，summary.json 最后写入，记录所有主要比较和敏感性结果、输入及检查点哈希。
