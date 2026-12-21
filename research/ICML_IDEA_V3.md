# ICML idea memo v3：三个可快速证伪的小众问题

日期：2026-11-01  
状态：文献调研完成一轮；没有训练模型、没有跑实验、没有写 `predictions.yaml`。

## 结论

| 排名 | 候选 | 一句话问题 | 推荐度 |
|---|---|---|---|
| 1 | 未知不是假 | 模型会不会把“证据不足”误判成“假”或“不可比”？ | 最高 |
| 2 | 逻辑冗余证据 | 两个逻辑等价的 prompt，多给冗余事实会不会让模型更自信？ | 次高 |
| 3 | 关系阶数瓶颈 | 控制实体数和边数后，order dimension 是否是小模型的隐藏瓶颈？ | 技术味重，备选 |

最推荐第 1 个：问题正常、有精确 posterior、有正文理论支撑，而且还能做行为和机制两层实验。

## 候选 1：未知不是假（open-world relational ICL）

### 问题

> 当上下文只给出部分比较事实时，模型能不能区分“查询被证据强制为假”与“证据不足，查询仍然未知”？

给定有限元素集和隐藏 partial order：

- 正事实：`a < b`；
- 负事实：`a ≮ b`；
- 查询回答：`true / false / unknown`。

在 open-world 语义下，正事实的传递闭包推出 true；负事实加传递性/反对称性可能强制 false；两者都不成立时，正确答案是 unknown，而不是 false。

### 正文证据

- [2608.14004 正文](D:/Desktop/icml/research/lit/text/2608.14004_full.txt) 的 Theorem 3 给出 exact open-world completion trichotomy：forced true / forced false / genuinely ambiguous。
- 该文明确区分 open-world 与 closed-world，并说明 4 元素枚举只是 model-free prevalence calculation，不是模型行为评估；limitations 还明确说，它不推断 unrestricted transformer 的能力边界。
- [2506.13608 正文](D:/Desktop/icml/research/lit/text/2506.13608_full.txt) 做过 LLM 在 poset 上的 ICL 实证，但主要用自然数 `<` 和整除关系，没有系统评估 abstract 元素上的 open-world unknown。
- [2603.04464 正文](D:/Desktop/icml/research/lit/text/2603.04464_full.txt) 研究 corrupted rule demonstration，不是“多个 completion 都合理”的 ambiguity。
- [2610.23936 正文](D:/Desktop/icml/research/lit/text/2610.23936_full.txt) 研究 concept recovery 和 over-specification，不是 relation 的 true/false/unknown 三分法。

### 最小实验

E0 不训练：取 4 个抽象符号，枚举全部 finite posets；随机抽正负事实，算 reflexive transitive closure；按 Theorem 3 给每个查询标 `true / false / unknown`；只保留标签唯一、三类都有的样本。控制总事实数、正负例比例、查询位置、token 数和元素数。

E1 再训练 2 层左右、宽度 64 的 tiny Transformer，输出三分类。先做一个 seed 的 smoke test，确认不是随机水平。

建议条件：

| 条件 | 变化 | 目的 |
|---|---|---|
| positive-only | 只有正事实 | 测 unknown 是否被当成 false |
| positive + negative | 加入负事实 | 测负事实是否真的缩小 version space |
| open-world instruction | 未提及关系可能为真 | 测语义指令是否有效 |
| closed-world instruction | 给出的是完整关系 | 测模型能否切换语义 |
| explicit unknown option | 输出包含 unknown | 测不会说不知道，还是不知道什么叫不知道 |

### 实验前预测

1. forced true 应明显高于 forced false 和 unknown；
2. unknown 的主要错误会是误答 false，即 closed-world bias；
3. 加负事实会改善 forced false，但不一定改善 unknown；
4. 即使 forced true 接近 100%，unknown 仍会低很多；
5. 显式 unknown 选项能改善一部分，但不会完全消除；
6. 用自然数 `<` 时预训练先验会显著抬高结果，abstract symbol 才能测 prompt-only induction。

### 停止规则

- E0 中 unknown 与 false 无法在表面统计上匹配，停止；
- tiny Transformer 连 forced true 都学不会，降到 3 个元素或更短上下文；
- 模型只是所有条件都答 false，说明任务或格式没学会，不要解释成 closed-world bias；
- unknown 与 false 表现完全一致且没有内部差异，改成更窄的 “incomparable vs unknown” 实验。

### 为什么可能够 ICML

不是“又做了一个 benchmark”，而是给出一个清楚的经验主张：

> 模型可以把关系链传递推理出来，却把“没有证据”当成“证据为假”；也就是说，逻辑推理能力和 epistemic boundary 是分离的。

如果再加入内部 probe 或 causal intervention，证明模型表征里有 ambiguity 信号但输出层没有用它，论文就比单纯准确率更有价值。

## 候选 2：逻辑冗余证据被当成独立证据

### 问题

> 如果两个 prompt 的逻辑内容完全相同，只是一个多给了重复或可推出的事实，模型的答案和置信度会不会改变？

理性更新应该只看 version space；逻辑冗余事实不应该增加 posterior。但 ICL 可能按“表面事实数量”计权，把同一个证据重复计算。

### 正文证据

- [Pattern Matching Limits 正文](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt) 把 function property-based generalization 单独列为 Type-II，指出 commutativity、input irrelevance 等全局性质是 coverage 之外的机制；但没有系统研究“逻辑冗余事实是否被当成独立证据”。
- [In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt) 的 Dcopy 专门测试 verbatim copying；模型在 Dcopy 上达到 100.0%，并定位到 layer 3 head 6 的 copying head。这说明 exact duplicate 会被复制机制利用，不能只做重复事实。
- [Are LLM Belief Updates Consistent with Bayes' Theorem? 正文](D:/Desktop/icml/research/lit/text/bayes_belief_clean.txt) 测了 LLM credence update 与 Bayes 的一致性，但没有控制“逻辑等价但表面事实数不同”的 prompt。

### 最小实验

构造同一个隐藏 poset 的多个逻辑等价 prompt：

| prompt 类型 | 内容 | 逻辑 posterior |
|---|---|---|
| minimal | 只给 cover facts | 基准 |
| entailed | covers + 传递闭包中可推出的事实 | 与 minimal 相同 |
| duplicate | covers + 重复事实 | 与 minimal 相同 |
| irrelevant | 另一个不连通 component 的事实 | 与 minimal 相同 |

关键控制：不要只测 exact duplicate；主要看 entailed facts；查询不要直接出现在上下文里；同时测答案、confidence / entropy 和内部 attention。

### 实验前预测

1. exact duplicate 会让置信度上升，这部分可能由 copying head 解释；
2. 更关键的是，entailed facts 也可能让置信度上升，即使 posterior 完全没变；
3. irrelevant facts 如果也改变置信度，说明模型按表面相关性而非逻辑相关性计权；
4. 训练时加入逻辑等价数据增强，可能改善 calibration，但不一定改善 answer invariance；
5. 如果模型对逻辑等价 prompt 完全不敏感，说明“证据计权”故事不成立。

### 停止规则

- effect 只出现在 exact duplicate，且能被 copy head 完全解释，停止；
- answer 和 confidence 都不随逻辑冗余变化，停止；
- 只有 prompt length 解释全部结果，改用等长 paraphrase 或插入长度控制。

## 候选 3：Order dimension 是不是隐藏瓶颈

### 问题

> 在控制实体数、事实数和图密度后，partial order 的 Dushnik–Miller order dimension 是否能预测 tiny Transformer 的 ICL 难度？

这不是“关系越复杂越难”这种泛泛说法，而是一个具体结构量：chain 的 order dimension 是 1；Boolean lattice `B_m` 的 order dimension 是 `m`；同一批 poset 可以有相同的元素数、边数、height，但 order dimension 不同。

### 正文证据

- [2608.14004 正文](D:/Desktop/icml/research/lit/text/2608.14004_full.txt) 给出 prompt-dependent coordinate decoder 的 exact boundary：`dim(P) <= s` 是充要条件；但正文明确说，这不等于 transformer hidden width、attention rank 或 task vector 数目的边界。理论留下了一个实证问题：真实小 Transformer 的宽度/表示是否真的被 order dimension 卡住？
- [REL 正文](D:/Desktop/icml/research/lit/text/relational_reasoning_rel_clean.txt) 的 Relational Complexity 是“同时绑定的独立实体/操作数的最小数量”，不是 Dushnik–Miller order dimension；可以用来做对照，但不能替代本候选。
- [2506.13608 正文](D:/Desktop/icml/research/lit/text/2506.13608_full.txt) 的 poset ICL 实证主要用 `<` 和整除，没有按 order dimension 做匹配对照。

### 最小实验

1. 选 n=6 到 9 的小 poset 族；
2. 匹配元素数、cover 数、height、width、查询类型；
3. 只改变 order dimension；
4. 训练 2 层 tiny Transformer；
5. 评估 held-out posets 和 held-out query；
6. 用 PCA / linear probe 估计 hidden state 需要多少独立坐标；
7. 改变 width / heads，看是否出现随 dimension 的阈值效应。

### 实验前预测

1. 固定元素数和事实数后，dimension 越高，held-out 准确率越低；
2. hidden representation 的有效维度会随 order dimension 上升；
3. 只训练低维 poset 的模型，在相同表面统计的高维 poset 上会失败；
4. 增加 width 或 heads 会缓解，但不会自动消除；
5. 如果 width 远大于 dimension 仍失败，说明瓶颈不是单纯坐标容量。

### 停止规则

- dimension 与 width/height/edge count 无法解耦，停止；
- 模型在所有 dimension 上都接近 100%，说明任务太简单；
- 只有 width 解释结果，order dimension 没有独立贡献，停止。

## 这轮明确不做的方向

| 方向 | 为什么不作为主线 |
|---|---|
| 输入无关性 / input irrelevance | [Beyond Prediction 正文](D:/Desktop/icml/research/lit/text/2610.23936_full.txt) 已系统测了 concept recovery 和 over-specification；[Algorithmic Account 正文](D:/Desktop/icml/research/lit/text/2610.35533_full.txt) 也在做 few-shot concept induction 里的 relevance。容易被认为换皮。 |
| 反例 / exception / noise | [SRE 正文](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt) 已明确区分 noise、exception、drift、rule expansion，并有 exact Bayesian 和小 Transformer 实验；[DeltaLogic 正文](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt) 也覆盖 minimal premise edits。 |
| 泛泛的 negative examples | [Task Schema and Binding 正文](D:/Desktop/icml/research/lit/text/task_schema_binding_clean.txt) 已看到负例严重破坏 schema；[Conflict 正文](D:/Desktop/icml/research/lit/text/2603.04464_full.txt) 也研究了 corrupted demonstration。必须把负例做成“逻辑约束”而不是“另一种表面模式”。 |
| Law ID vs Law Use | [When can transformers compositionally generalize in-context? 正文](D:/Desktop/icml/research/lit/text/when_comp_icl_clean.txt) 已报告 task inference 与 task execution 的分离。 |
| witness locality / token distance | [Geometry of Contextual Relations 正文](D:/Desktop/icml/research/lit/text/geometry_contextual_relations_clean.txt) 已表明模型按 order of mention 寻址，不是 token distance。 |

## 下一步

我不会直接开跑。你选一个方向后，顺序是：

1. 先把该方向的 H1–H5 和 E0/E1 预测写进 `research/predictions.yaml`；
2. 只跑 E0：枚举数据、算 exact posterior、检查类别平衡和 surface controls；
3. E0 通过后，再做 1 个 seed 的 E1 smoke test；
4. 每次实验前先追加预测，跑完只追加 observed / verdict，不回改预测。

如果在 E0 就发现 unknown 与 false 无法在表面统计上对齐，或者模型连 forced true 都学不会，我会按停止规则换方向，不把失败结果包装成结论。

## 证据等级与本地正文

本 memo 的核心判断来自本地可读正文，不是只看标题：

- [2608.14004 正文](D:/Desktop/icml/research/lit/text/2608.14004_full.txt)：Theorem 3、open/closed-world、order-dimension boundary、limitations；
- [2506.13608 正文](D:/Desktop/icml/research/lit/text/2506.13608_full.txt)：已有 poset ICL 实证、任务与 unknown 选项；
- [2603.04464 正文](D:/Desktop/icml/research/lit/text/2603.04464_full.txt)：demonstration conflict、corrupted rule、内部 head；
- [2610.23936 正文](D:/Desktop/icml/research/lit/text/2610.23936_full.txt)：concept recovery、ambiguity、over-specification；
- [Pattern Matching Limits 正文](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt)：Type-II function property-based generalization；
- [In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt)：Dcopy、copy head、duplicate facts；
- [SRE 正文](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt)：noise / exception / drift / expansion；
- [DeltaLogic 正文](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt)：minimal premise edits；
- [REL 正文](D:/Desktop/icml/research/lit/text/relational_reasoning_rel_clean.txt)：Relational Complexity。

