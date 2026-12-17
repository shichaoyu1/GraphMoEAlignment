# Idea 3 · 个性化选路可行性

运行 `bash scripts/run_idea3_oracle_autodl.sh`。默认复用 output/idea3_sequence/run_20261217_103611_7VTr7f 的五份开发折 CSV、共享权重、summary.json 和 oof_predictions.csv，以及 output/idea3_sequence_swap/run_20261217_154041_ev07eL 的汇总、各队列 pair_predictions.csv 和外部 checkpoints.csv。输入包和 UTSW 元数据沿用序列交换脚本。缺少影像缓存时只读取原始 T2。可用 IDEA3_SEQUENCE_SOURCE、IDEA3_SWAP_SOURCE、IDEA3_SEQUENCE_INPUTS、IDEA3_DATA_ROOT、IDEA3_METADATA 覆盖路径。

## 上界

用原始投影后 Grade 3 概率计算 Brier。对每位患者在固定序列数下，用参考等级找出最低损失的子集。仅作回顾性诊断。预算 1、2、3 的基准依次为 T2、T2+FLAIR、T1+T2+FLAIR。0 与 4 都只有一种选择。

- constant_gap 为基准减去队列内事后最佳固定组合的风险，候选必须含 T2。
- personalization_gap 为上述事后最佳固定风险减去逐人含 T2 的 Oracle 风险。
- first_read_gap 为含 T2 的 Oracle 风险减去任意同成本 Oracle 风险。
- 三项相加等于 unrestricted_gap。t2_gap 等于前两项之和。事后最优组合仅作为参照，不参与拟合。区间以观察到的最优固定组合为条件。
- 双序列另在同折内重排参考等级，外部按队列重排。每次重新找最佳固定和逐人最佳组合。shuffled_two 用来衡量即使等级和预测无关，使用真值挑选仍能产生多大的表观收益。

## 可预测性

主预算为 2，先读 T2，再从 T1、T1ce、FLAIR 选一条。相对固定 T2+FLAIR，拟合两项逐患者 Brier 改善，保留 FLAIR 的预测改善为零，执行预测改善最大的动作。用训练集标准化并固定岭回归惩罚系数为训练人数。依次比较常数、报告含报告预测概率、加入 T2 概率、再加入预测熵与报告概率差绝对值、再加入 T2 图像特征。每一组仅使用选路时能看到的输入。

本地模式省略 --embeddings，使用 UTSW 58 名患者的折外预测拟合，评价 WAW 和 TCGA。图像特征包括整幅 T2 正值占比、均值、标准差、分位数和三个方向的平均绝对差分。服务器 --embeddings 模式改用冻结编码器的 16 维特征。每个探针只用对应检查点的开发折拟合，开发折也用于原模型选轮。UTSW 在原测试折评价。外部先平均五个探针的候选收益再选一组，五个冻结模型共用这一组合。服务器模式核对开发风险、报告和 T2 预测的回放。两模式拟合样本与特征均有变化，比较图像增量应使用各自模式内的 vs_uncertainty。

## 复核

结果写入 output/idea3_oracle/run_*/。summary.json 最后生成。各队列 oracle.csv 和 probes.csv 保留逐患者上界、预测收益、实际收益和动作。gain 为固定 T2+FLAIR 减当前探针的 Brier，vs_constant 为训练集常数决策减当前探针。allocation_gain 在同折内保留实际序列组合使用频率，以随机分配期望损失减真实分配损失。mse_improvement 是常数预测器减当前探针的收益预测均方误差。正值均支持探针。按患者配对重抽 10,000 次，UTSW 按折分层，区间条件为已拟合的策略及观察到的动作频率。

仅凭 Oracle 上界无法判断选路可学习。进入下一阶段应同时检查相对常数、相对仅报告和固定组合频率下的分配收益，关注跨队列方向与区间。当前外部队列已经参与多轮探索。
