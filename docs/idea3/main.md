# Idea 3 主实验 · 分子规则内的 MRI 分级

当分子报告将允许集合限定为 Grade 2 或 3 时，本人 MRI 是否比其他合格患者的 MRI 更有用？再单独检验加入本人 MRI 后，分级预测相对于仅报告有无改善。三个队列及序列结果均已查看，属于探索性复核。增加训练种子检验初始化和训练波动，不能增加患者数或提供新的独立验证。

## 运行

在 AutoDL 仓库根目录执行 `bash scripts/run_idea3_main_autodl.sh`，脚本自动转入后台。每次在 `output/idea3_main/run_*/` 新建目录。另加 `--smoke` 会训练第 0 折的微型样例，跑一轮并检验两个外部队列的推理接口。

| 输入变量 | 默认路径 |
|---|---|
| IDEA3_SWAP_SOURCE | output/idea3_sequence_swap/run_20261217_154041_ev07eL |
| IDEA3_SEQUENCE_INPUTS | output/sequence_external_v1.npz，也查找 output/idea3_sequence_external/sequence_external_v1.npz |
| IDEA3_METADATA | /root/autodl-tmp/dataset/UTSW_Glioma_Metadata-2-1.tsv |
| IDEA3_DATA_ROOT | /root/autodl-tmp/dataset/UTSW-Glioma |

第一组复用已有五折交换归档的 summary.json 与 UTSW、WAW、TCGA 三份 pair_predictions.csv。另两组使用原始 UTSW 四序列、临床表和外部输入包，复用同一份新建的固定视野缓存。不需要 Oracle、ROI、旧训练缓存或旧权重。默认 CUDA、批量 8，允许通过 IDEA3_PYTHON、IDEA3_DEVICE、IDEA3_BATCH_SIZE 设置。

仅分析现有一组五折预测时，可在本地执行下面的命令。将三个变量替换为实际路径。要复算三组结果，在末尾加 `--replicas` 和包含 seed201、seed301 的运行目录。

```bash
python scripts/run_idea3_module.py glioma.cli.idea3_main \
  --swap "$IDEA3_SWAP_SOURCE" --inputs "$IDEA3_SEQUENCE_INPUTS" \
  --metadata "$IDEA3_METADATA" --output output/idea3_main/replay
```

## 比较与分析

- 复用[原始分折、训练和选轮](sequence_budget.md)。在 618 名有分级的 UTSW 患者中，每次留一折测试，下一折开发，其余三折训练。保留共享模型、全部 16 个 MRI 子集和 25 轮训练。每折随机种子为基数加折号，基数依次为 101、201、301。沿用原加载器的样本顺序。原实验关于个性化选路的判据及结果保持不变。
- 采用同一个固定双序列组合 T2+FLAIR，掩码为 12。这个选择沿用看过数据后的比较，和按各开发折分别挑的 fixed2 有区别。对照包括同一网络的报告分支、独立报告模型、T2、随机双序列与全四条。随机策略取六种双序列的平均损失。只衡量模型可见的序列数，不能据此推断扫描时长或临床替代性。
- 共享模型的掩码 0 仅关闭推理时的 MRI 输入。独立报告对照则在训练折的规则激活者上重新拟合 Grade 3 二分类逻辑回归，使用相同的四字段独热编码，L2 正则、C 为 1，省略资格位。两者的训练样本和任务不同。独立报告模型只在允许集合内输出概率。未用外部结局拟合模型、校准或选路。
- 沿用[交换协议](sequence_swap.md)。UTSW 使用折外预测和同折供体，WAW、TCGA 在队列内交换，逐对先平均五模型概率。每一训练种子先计算损失，然后对相同受者和供体取种子平均。患者等权，主效应为所有其他供体的平均 Brier 减本人 Brier。相对各对照的收益为该对照本人 Brier 减固定 T2+FLAIR 本人 Brier。正值支持后者。区间跨零不能解释成等效。
- 核验每个受者及供体编号、折、参考等级、完整有向配对、投影前 Grade 4 概率和仅报告概率不随供体变化、投影后禁止等级概率不超过 1e-6。95% 区间来自 10,000 次受者配对 bootstrap，UTSW 按折分层，限同取材点分析按点分层。区间以模型和供体池为条件。另给出按参考等级分组和去一折分析。参考等级不参与供体筛选。
- 在各交换池内做 10,000 次一对一 MRI 身份置换。每次随机选一个完整排列，允许固定点，每个受者以重新配对的 MRI 为本人，以剩余供体为对照。六种双序列共用排列，分别计算 T2+FLAIR 单侧置换 p 和最大差值校正 p。校正仅覆盖同一口径内六种组合，依赖池内可交换假设，无法消除历史探索的选择偏差。
- 敏感性分析包括限四个报告字段编码相同的交换，TCGA 限同取材点及去掉 DU-8164 的受者与供体。相同缺失编码也算相同，单人池排除。外部校准另用各自种子 UTSW 折外预测拟合每个子集的 logit 截距，独立报告模型单独校准。

## 文件

顶层 summary.json 最后写入。正式三组运行应显示 mode 为 main、seed_bases 为 [101, 201, 301]。results.md 与 main.png 或 main.pdf 提供表图。seeds.csv 对比不同训练种子。patient_results.csv 保留逐患者损失，主表取 scope 为 all 且 mode 为 raw 的行。report_predictions.csv 为独立报告概率。新训练的权重、开发预测、逐检查点及逐对概率在 seed201 和 seed301 下。分析时只下载顶层 summary.json 即可。
