# 选定方向：Idea 1 的机制审计

> **更新（2026-11-02）**：本文件保留第一轮 pilot 的分析轨迹。最终数据使用
> 无重图池、5 个 Path-Star seeds、3 个 orbit seeds、因果 patch 和 1.25M
> scaling 检查。请以 [MANUSCRIPT.md](MANUSCRIPT.md)、
> [REVIEWER_CHECKLIST.md](REVIEWER_CHECKLIST.md) 和
> [results/final_summary.md](results/final_summary.md) 为准。

日期：2026-11-01  
结论状态：已完成文献核验、预注册、2 层微型模型实验、3 个 seed 的主对照、反事实终点控制、MTP 撤除实验和随机终点负对照。

## 1. 先说结论

我选择 **Idea 1**，但原始命题需要改写。

“MTP 会诱导隐藏层形成高精度未来状态”这个说法，不能直接作为论文主线，原因有两个：

1. 已有工作已经比较过 NTP/MTP 的内部规划状态，并明确提醒线性 probe 会把 probe 自身学到的信息误当成模型机制。
2. 我们的首轮结果没有复现“第一层前瞻表征”。MTP 的主要效果是学会**合法的局部走法**，不是根据终点选择正确路线。

当前最有价值、也最可能形成 ICML 分析型论文的主张是：

> **MTP 的规划收益可能来自目标无关的局部动作覆盖；token 准确率上升不等于模型形成了目标条件化的前瞻状态。**

机制上的两条证据：

| 现象 | 观测 | 含义 |
|---|---:|---|
| 第一层解码 | 未知第一步节点 probe 约 11%–15% | 第一层没有形成第一步规划状态 |
| 可见终点 | MTP 第一层终点 probe 约 100% | 只说明输入可读取，不是前瞻 |
| 第二层与输出 | 第二层第一步 probe 和输出同步 | 关键状态在更后层 |
| 局部合法性 | MTP 约 99.95% 的预测是中心邻居 | 模型学会“走一条合法边” |
| 目标配对 | 同一图交换终点后，两边都选对约 8%–11% | 没有稳定的目标条件化路线 |
| 随机负对照 | 正确换终点与换图外随机节点，敏感率几乎相同 | 端点变化只造成通用 prompt 扰动 |
| 撤除 MTP | 第二层局部步 probe 保留，目标敏感性下降 | 保留的是局部动作状态，不是规划 |

![三组机制诊断](D:/Desktop/icml/experiments/mtp_lookahead/results/summary.png)

## 2. 为什么仍选 Idea 1

三个方向里，Idea 1 的实验闭环最短，而且可以直接做因果对照：

| 方向 | 优势 | 主要风险 |
|---|---|---|
| MTP 机制 | 可构造目标反事实、层级探针、辅助损失撤除 | 已有近期工作覆盖“NTP vs MTP 规划” |
| Muon weight decay | 有清晰奇异值动力学 | 优化器实现和梯度归一化细节容易制造伪结论 |
| WSD 后期 loss 暴跌 | 现象直观 | EMA 很容易解释掉大部分收益，机制贡献容易变成调度消融 |

Idea 1 的真正切口不是“再做一个 MTP 消融”，而是回答：

> **预测未来 token 的辅助损失，什么时候迫使模型形成路线，什么时候只是在增加合法动作覆盖率？**

这是一个机制问题，不是性能排行榜。

## 3. 必须正视的文献撞车

### 3.1 直接比较 NTP/MTP 内部规划

[Internal Planning in Language Models](https://arxiv.org/abs/2509.25260) 已经：

- 在 CFG、Path Finding 和 OpenWebText 上比较 NTP/MTP；
- 用 VQ-VAE 压缩隐藏状态并估计 mutual information；
- 分析规划 horizon 和 alternative branches；
- 明确警告 linear probe 可能混淆 probe 的信息与模型的信息；
- 报告 MTP 只“温和地”减少 myopic behavior，规划主要是 task-dependent。

因此，原计划中“目前缺乏机制定论”的表述不成立。

### 3.2 Path-Star 性能结论已经发表

[Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](https://arxiv.org/abs/2610.31439) 已经：

- 用 Path-Star 证明 MTP 改善最短路径学习；
- 把收益归因于更密的监督和 implicit mixed-hop curriculum；
- 明确说明他们没有做 hidden-state probe。

所以“MTP 在 Path-Star 上更强”没有新意。

### 3.3 表征瓶颈主张已有前作

[Efficient Joint Prediction of Multiple Future Tokens](https://arxiv.org/abs/2503.21801) 提出 JTP，希望用共享表示瓶颈形成 short-horizon belief state，但主要证据是路径准确率，不是层级或反事实机制分析。

这三篇合在一起给出明确空白：

> 需要区分 **未来 token 是否可预测**、**潜在状态是否可读取**、**模型是否真的用目标选择动作**。现有工作主要覆盖前两者，目标反事实与撤除后的状态行为仍未系统化。

## 4. 当前实验设计

代码是单文件实现，固定随机种子，预注册预测与结果分离。

| 项目 | 设置 |
|---|---|
| 模型 | 2 层 decoder-only Transformer |
| 参数 | 约 29.8 万 |
| 宽度 / 头数 / FFN | 128 / 4 / 256 |
| 图结构 | 2 条四节点臂，32 个无语义节点 token |
| 防倒推捷径 | 终点加入 6 个无关 incoming parent |
| NTP | 只看下一个 target token |
| Marginal MTP | 3 个独立辅助头，预测未来 2/3/4 步 |
| 探针 | 答案起点处第一层、第二层残差 |
| 主行为指标 | 首步正确率、合法局部走法率、配对目标正确率 |
| 反事实 | 同一图交换两条正确臂的终点 |
| 负对照 | 把终点换成图中不存在的随机节点 |
| 状态干预 | 第 500 步关闭全部 MTP 辅助损失，继续 NTP 500 步 |

### 为什么必须加入随机终点负对照

只看“交换正确终点后预测变了”，会把 token 身份变化误判成目标规划。负对照把终点换成图外节点，保持 prompt 长度与位置不变。只有

`P(change | valid alternative endpoint) - P(change | random out-of-graph endpoint)`

才接近“目标特定信息”的行为证据。

## 5. 主结果

### 5.1 三 seed NTP/MTP 对照

600 步、带 6 个倒推伪父节点：

| 方法 | Seed | 首步正确 | 合法局部走法 | 配对目标正确 | L1 首步 probe | L2 首步 probe |
|---|---:|---:|---:|---:|---:|---:|
| NTP | 0 | 16.1% | 33.5% | 0.02% | 11.8% | 16.4% |
| NTP | 1 | 17.3% | 35.7% | 0.02% | 11.8% | 17.5% |
| NTP | 2 | 17.0% | 33.4% | 0.02% | 12.7% | 15.9% |
| Marginal MTP | 0 | 48.7% | 98.8% | 6.3% | 12.7% | 50.2% |
| Marginal MTP | 1 | 50.8% | 99.5% | 6.2% | 11.1% | 50.9% |
| Marginal MTP | 2 | 21.7% | 43.4% | 0.1% | 15.1% | 23.4% |

seed 2 的 MTP 在 1200 步也只到 28.9%，说明所谓相变强烈依赖初始化和数据顺序。

### 5.2 撤除 MTP 后的状态

seed 0，500 步 MTP 后切回 NTP：

| 指标 | 第 500 步 | 第 1000 步 |
|---|---:|---:|
| 首步行为 | 48.0% | 48.4% |
| 合法局部走法 | 98.0% | 99.95% |
| 配对目标 | 5.1% | 8.1% |
| L2 首步 probe，重新拟合 | 49.0% | 49.9% |
| L2 首步 probe，冻结 | — | 49.8% |
| 正确终点 vs 随机终点敏感率 | 60% vs 61% | 18% vs 17% |

这里“特征惯性”确实存在，但保留的是局部动作状态，不是目标规划状态。冻结探针几乎不衰减，说明表示信息没有被简单擦除；目标特定敏感率下降，说明撤除 MTP 改变的是输出如何使用状态，而不是局部状态是否还存在。

### 5.3 随机负对照

1000 步：

| 方法 | 首步正确 | 局部合法 | 配对目标 | 正确终点敏感 | 随机终点敏感 | 差值 |
|---|---:|---:|---:|---:|---:|---:|
| NTP | 18.9% | 36.9% | 0.5% | 20.8% | 24.0% | -3.1 pp |
| Marginal MTP | 49.6% | 99.95% | 10.8% | 35.4% | 35.4% | +0.05 pp |
| MTP 500 后撤除 | 48.4% | 99.95% | 8.1% | 18.0% | 17.4% | +0.6 pp |

边际 MTP 的“目标敏感性”与图外随机 token 完全相同。这是当前最强的反证。

### 5.4 Ranking MTP

简化 Plackett-Luce ranking 目标训练 1200 步后，首步正确率 16.9%，合法局部走法 34.7%，正确终点与随机终点敏感率几乎都为 0。

这只能说明“当前这个极简 ranking 实现没有解决问题”，不能外推到 Frydenlund et al. 的动态 RITF；后者有更完整的 target window、ranking loss 和 tokenization。

## 6. 预注册审计

| 预测 | 结果 | 判定 |
|---|---|---|
| H1：MTP 第一层 step2/step3 probe ≥45%，领先 NTP ≥20 pp | L1 约 10%–15% | 失败 |
| H1C：去倒推捷径后 MTP 首步 ≥65%，L1 首步 ≥40% | 首步约 49%–51%，L1 约 11%–13% | 失败 |
| H1R：简化 ranking MTP 首步 ≥75% | 600 步 12.8%，1200 步 16.9% | 失败 |
| H1G：有效换终点敏感率 ≤10% | 单看换终点为 58.5% | 表面失败 |
| H3G：有效终点减随机终点敏感率 ≥20 pp | 差值 0.05 pp | 明确失败；随机负对照抵消了表面终点敏感性 |
| H2G：L2 首步信息保留 | 冻结和 refit probe 均保留 | 通过 |
| H2G：撤除后目标敏感率仍 ≥30% | 降到 18% | 失败 |

预测失败不是本轮工作的负面结果。它直接指出了原假说的错误：**输出准确率上升来自局部合法动作覆盖，而不是正确目标规划**。

## 7. 可以重构成什么 ICML 论文

建议暂定题目：

> **Local Action Coverage Is Not Lookahead: A Counterfactual Audit of Multi-Token Prediction**

贡献应是三层，而不是只说 MTP 有没有变强：

1. **审计协议**：正确终点交换 + 图外随机终点负对照，分离目标信息、token 扰动和合法动作。
2. **层级机制**：第一层只暴露 query 中可见的终点；第一步动作状态在第二层与输出共同出现，撤除 MTP 后仍保留。
3. **训练目标边界**：边际 MTP 可以提高合法动作覆盖率，却不保证目标条件化；需要新的 joint/ranking 或目标反事实训练目标。

这套主张避开了已有工作的正面撞车，因为已有工作主要报告“MTP 平均上更会规划”，本文研究的是**什么时候这个平均结论是局部捷径伪装的**。

## 8. 下一步实验

按信息增益排序：

1. **精确复现 RITF/ranking MTP**：使用原论文动态 future window 与 ranking，而不是当前简化版；比较 marginal MTP 和 RITF 在同一反事实协议下的差异。
2. **第二任务**：加入括号嵌套算术或 hidden-rule orbit，验证“未来 token 不在输入中”时 MTP 是否形成第一层前瞻状态。
3. **因果消融**：在第二层沿首步 probe 方向做 activation patching 或 projection-out，测量输出和配对目标准确率的下降，避免只依赖 probe 解码率。
4. **层级扫描**：2/3/4 层、宽度 64/128、5 seeds，检查“第一层无规划、第二层出现局部动作”是否为深度和宽度稳定现象。
5. **规模验证**：125M 参数、FineWeb-Edu 子集、2–3 个随机种子；只做核心路径，不做完整超参搜索。
6. **weight decay**：比较 λ 对局部动作方向和目标条件方向的影响，检验低秩目标特征是否更耐冲刷。

## 9. 停止与改题条件

- 在精确 RITF 或第二任务中，如果“有效终点减随机终点”的敏感率稳定超过 20 pp，且层级探针支持第一层目标状态，则原始“前瞻规划”故事仍有希望。
- 如果只有合法动作率上升，配对目标始终接近随机，论文应写成机制审计与负结果，而不是“MTP 规划能力”。
- 如果 124M 规模上反事实效应消失，则只能作为 tiny-model learnability 观察，不足以投 ICML 主会。
- 如果线性 probe 与 activation patching 结论冲突，以 causal intervention 为准。

## 10. 本地文件

- [实验代码](D:/Desktop/icml/experiments/mtp_lookahead/pilot.py)
- [总预注册](D:/Desktop/icml/experiments/mtp_lookahead/PREREGISTRATION.md)
- [观测日志](D:/Desktop/icml/experiments/mtp_lookahead/OBSERVATIONS.md)
- [结果汇总图](D:/Desktop/icml/experiments/mtp_lookahead/results/summary.png)
- [运行记录](D:/Desktop/icml/experiments/mtp_lookahead/results/runs.jsonl)
- [运行说明](D:/Desktop/icml/experiments/mtp_lookahead/README.md)

