# ICML idea memo：见证局部性（Witness Locality）

> **已失效（2026-11-01 第二次正文审计）**：`witness dispersion / 间距` 被 Geometry 正文直接反证；`k_L` 与 REL 的 Relational Complexity 高度重合；`law inertia` 与 DeltaLogic/SRE 撞题。请勿按本文的 H2、P2–P4、P6 直接开工。新的候选见 [ICML_IDEA_V2.md](D:/Desktop/icml/research/ICML_IDEA_V2.md)。

日期：2026-11-01  
状态：已完成一轮正文级文献调研；尚未训练模型、尚未写预测文件、尚未跑实验。  
目标：在笔记本上用小模型、短训练时间验证一个可证伪的问题，并预先写下每次实验的预测。

---

## 0. 先给结论

### 原来的 `law inertia` 不能再当主线

我读完正文后确认：**“模型遇到最小反例后仍坚持旧律”这个现象本身已经不够新**。

- [DeltaLogic 正文](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt) 已经把“最小前提编辑后的 belief revision failure”做成 benchmark，并明确使用 **inertia** 这个词；正文报告 Qwen3-1.7B 在需要改答案的 episode 上 inertia 达到 0.600。
- [When Should an In-Context Learner Expand Its Hypothesis Space? 正文](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt) 更进一步：它把 noise、exception、drift、rule 四类失败放在同一个 Structural Revision Environment 中，给出 **exact Bayesian calculation**，并训练小 Transformer 比较“局部修补”与“扩展假设空间”。正文还专门区分了 detection 和 decision。

所以，如果新论文只是说“模型有代数律惯性”，审稿人会直接把这两篇放在桌上。**不能这么写。**

### 新的主线

> **一条律能不能被模型用起来，不只取决于证据覆盖率，还取决于证明这条律所需的“见证”有多难绑定。**  
> 同一组事实、同一条律、同样的 token 数，只改变见证事实在上下文中的间距，模型就可能从“用律”退化成“抄局部模式”。  
> 这不是 coverage 问题，也不是普通的 context length 问题，而是 **witness binding cost** 问题。

一句话版本：

> **A law is a global constraint, but a Transformer may implement it as a local motif.**

核心变量不是“总共有多少事实”，而是：

- `k_L`：用律 `L` 推出查询答案所需的最小事实数；
- `d_L`：这些见证事实在上下文中的分散程度；
- `c_L`：证伪 `L` 所需的最小反例事实数。

主假设：

> 在 coverage、总事实数、查询类型、训练分布都匹配时，`law-use` 随 `k_L` 和 `d_L` 上升而下降；并且 `d_L` 的惩罚与 `k_L` 有交互。  
> 精确 Bayes 推断对事实顺序不变；模型出现顺序敏感，说明它没有把律当成全局约束，而是在做局部绑定。

---

## 1. 正文调研：哪些工作已经做掉了什么

这一轮不是只看摘要。下面的判断来自本地抽取的 PDF 正文；链接都指向正文文本。检索覆盖 arXiv API、OpenReview 公开元数据、论文 PDF、以及已有本地全文库。

### 1.1 最直接的邻近工作

| 论文 | 正文实际做了什么 | 对本 idea 的影响 |
|---|---|---|
| [Characterizing Pattern Matching and Its Limits on Compositional Task Structures（ICLR 2026）](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt) | 形式化 Type-I functional-equivalence coverage，给出两跳任务的紧样本复杂度；正文 §9.2 明确把 **Type-II: function property-based generalization** 列为未来工作，例子就是 commutativity / input irrelevance，并说这类性质“holds across all inputs, not only those observed”。 | 这是我们最直接的空白声明：**Type-II 还没有被系统研究**。但只做“commutativity 能用”不够，必须解释它何时不能用、为什么不能用。 |
| [In-Context Algebra（ICLR 2026）](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt) | 4 层、8 head、hidden 1024，k=200 facts；训练 groups，测 verbatim copy、commutative copy、identity、closure cancellation、associative composition。正文报告复制 100%、commutative copying 99.0%、identity 100.0%、closure cancellation 97%，而 **associative composition 只有 60.2%（k=50）和 56.5%（k=100）**。正文还用 PCA steering + false identity fact injection 做局部机制分析。 | 律的使用确实存在；但正文没有系统操纵 **witness 数、witness 间距、同一个 multiset 的排列、精确 Bayes 对照**。false identity 实验是耦合了 steering 的局部干预，不是干净的单反例撤销实验。 |
| [When Should an In-Context Learner Expand Its Hypothesis Space?（arXiv 2026）](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt) | 构造 SRE：同一失败可以来自 noise、local exception、drift 或当前假设类之外的 rule；给出 exact Bayesian 与 exact normative one-shot decision；训练小 Transformer，并测多个 LLM。正文 §7 的结论是 detection 与 decision 可分离，语言模型没有把 history 变成 expansion value。 | **这是对原 `law inertia` 主线的正面撞题。** 但它研究的是“局部修补还是扩展假设类”的决策，不研究代数律的证明见证，也不研究事实顺序/绑定成本。 |
| [DeltaLogic（ICLR 2026 Workshop）](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt) | 把 FOLIO / ProofWriter 转成最小 premise edit episode；测 small causal LMs 的 initial accuracy、revision accuracy、inertia、over-flip、abstention。正文明确说这是 measurement contribution，不是机制解释；限制里也承认只做 single-step revision。 | 再次说明“最小编辑后不修订”本身不新。新工作必须回答 **为什么有些律更难撤销**，而不是再报一次 inertia。 |
| [Grokking Finite-Dimensional Algebra（ICML 2026）](D:/Desktop/icml/research/lit/text/algebra_grokking_clean.txt) | 用 structure tensor 统一有限维代数；比较 associativity、commutativity、unitality 对 grokking 的影响；主实验是 n=2、F7，随机划分完整表并改变训练比例。正文 limitation 明确承认 n=2 限制。 | 已经证明代数性质会影响训练动力学；但没有 partial context 下的律使用、见证局部性或反例撤销。 |
| [HyperCube（ICLR 2025）正文](D:/Desktop/icml/research/lit/hypercube_official_jina.txt) | 从 partial observations 恢复 group/group-like BOC；n=97–120；body 报告 group/group-like 约 18% 数据即可满分，HyperCube-SE 约 5%；open questions 明确要 generalization bounds。 | 不能把“补 Cayley 表”当新 idea。它关心表恢复，不关心一个律在上下文中的 witness 组织方式。 |
| [A Differentiable Measure of Algebraic Complexity（2026）](D:/Desktop/icml/research/lit/text/group_structure_measure_clean.txt) | 理论 landscape 建立在 fully observed table 上；正文 limitation 说 empirical validation 仍是 small-scale、fully observed，partially observed 是 open empirical challenge。 | 部分观测仍有空间，但“partial completion”本身已经拥挤；必须做律级因果问题。 |
| [Open Problem: Separating Geometric and Algorithmic Compression via Cayley-Table Completion（2026）](D:/Desktop/icml/research/lit/text/cayley_open_problem_clean.txt) | 明确把 Cayley-table completion 的 exact recovery bounds、以及推广到更广 discrete algorithmic axioms 列为 open problem。 | 方向有需求，但完整 exact recovery 太重，不适合本轮笔记本实验。 |

### 1.2 必须承认的“信念修订”邻近文献

| 论文 | 正文实际做了什么 | 影响 |
|---|---|---|
| [In-context learning agents are asymmetric belief updaters（2024）](D:/Desktop/icml/research/lit/text/asymmetric_belief_clean.txt) | 用三个 instrumental learning 任务研究 LLM 的 in-context 更新；发现对 better-than-expected outcome 学得更多，counterfactual feedback 会反转，去掉 agency 后消失；meta-RL agents 也有类似模式。 | 说明 LLM 的更新不是对称 Bayes；但任务是自然语言/认知任务，不是精确代数律。 |
| [Are LLM Belief Updates Consistent with Bayes' Theorem?（ICML 2025 Workshop）](D:/Desktop/icml/research/lit/text/bayes_belief_clean.txt) | 提出 Bayesian Coherence Coefficient（BCC），比较多个预训练 LLM 的 credence update 与 Bayes 的一致性；结论是更大模型更接近 Bayes。 | 这是概率 credence，不是 exact law；不能替代我们的 exact posterior baseline。 |
| [Are LLMs classical or nonmonotonic reasoners? Lessons from generics（2024）](D:/Desktop/icml/research/lit/text/nonmonotonic_generics_clean.txt) | 用 “birds fly / penguins don’t fly” 这类 generics 和 exceptions 测七个 LLM；正文发现它们会在 supporting/irrelevant exemplars 加入后失去稳定信念。 | 这是自然语言 exception handling；没有 exact law、witness cost 或排列不变性。可以作为“例外处理存在困难”的旁证，不能当撞题。 |
| [The Counterexample Game（2026）](D:/Desktop/icml/research/lit/text/counterexample_game_clean.txt) | 让一个模型生成哲学概念的反例，另一个模型修补定义，迭代多轮；人类和 LM judge 评反例有效性；正文报告迭代后定义变长但准确率不升。 | 研究的是概念分析与修补，不是代数律；没有精确 Bayes 或小模型训练。 |
| [Can Language Models Falsify?（2025）](D:/Desktop/icml/research/lit/text/can_lm_falsify_clean.txt) | 提出 REFUTE benchmark：给错误算法解，让 LM 生成 counterexample input；用代码执行验证；正文报告最强 reasoning agents 也只能覆盖不到 9% 的错误解。 | 研究“生成反例”的能力，不是“已有反例是否撤销律”。 |
| [Thought without systematicity?（2026）](D:/Desktop/icml/research/lit/text/thought_without_systematicity_clean.txt) | 把认知科学 rule induction 任务做成 isomorphic variants，测 GPT/Claude/Gemini 等；正文发现模型能做某个 variant，却在结构等价 variant 上失败。 | 说明“会做某个版本”不等于系统性掌握规则；这支持我们做结构变量控制，但没有做代数律 witness locality。 |

### 1.3 其他容易撞车、但正文里没有打到我们的工作

| 论文 | 正文实际做了什么 | 为什么不构成直接撞题 |
|---|---|---|
| [When can transformers compositionally generalize in-context?（ICML 2024 Workshop）](D:/Desktop/icml/research/lit/text/when_comp_icl_clean.txt) | modular multitask regression；vanilla Transformer 难以 compositionally generalize，加入 task inference/execution bottleneck 后可改善。 | 任务是模块组合，不是代数律；没有 witness 数、事实间距或反例。 |
| [In-Context Learning with Hypothesis-Class Guidance（2025）](D:/Desktop/icml/research/lit/text/hypothesis_class_guidance_clean.txt) | 在上下文里给出有限 hypothesis class 的描述和样本；研究 hypothesis-class generalization、样本复杂度、instruction 的作用。 | 假设类是被显式描述和枚举的；没有证明 witness 的联合绑定，也没有“同一组事实换顺序”。 |
| [Selective Induction Heads（2025）](D:/Desktop/icml/research/lit/text/selective_induction_heads_clean.txt) | interleaved Markov chains；Transformer 学会选正确的 lag / causal structure；给出 3 层构造和 asymptotic MLE 分析。 | 是因果结构选择与 induction head 机制；不是代数律，也没有多事实证明或反例撤销。 |
| [Can Neural Networks Learn Small Algebraic Worlds?（2026）](D:/Desktop/icml/research/lit/text/algebraic_worlds_clean.txt) | 在固定 group operation 上训练窄 MLP/Transformer，再 probe commutativity、subgroup 等；正文发现 commutativity 有信号，identity 概念无法稳定提取。 | 表示 probe 不是行为测试；没有 in-context law inference、witness 组织或反例。 |

### 1.4 撞题检查的结论

在可以读到正文的工作里，**没有发现**同时研究以下三件事的论文：

1. 同一个代数律的 **最小证明见证** 有多少事实；
2. 保持事实 multiset 不变，只改变 witness 在上下文中的间距；
3. 用 exact Bayes 作为置换不变/反例后验为零的规范基线。

因此可以把问题锁在：

> **Witness locality / binding cost of in-context algebraic laws.**

这不是“law inertia”换皮，因为主实验不是测“是否修订”，而是测 **同一条律在不同见证布局下能否被使用**。反例实验只是第二个验证面。

---

## 2. 形式化问题

### 2.1 数据生成

在一个有限集合 `X = {1,...,n}` 上采样一个二元运算：

`f: X × X -> X`

上下文是一组事实：

`S = {(a,b,f(a,b))}`

查询是未给出的一个格子：

`q = (x,y)`

模型要预测 `f(x,y)`。

训练时，每个序列的符号映射随机化；因此模型不能靠固定 token 的全局含义，只能从上下文推断运算。

### 2.2 律与见证

候选律：

- `C`：commutativity，`f(a,b)=f(b,a)`；
- `I`：identity，存在 `e` 使 `f(e,a)=f(a,e)=a`；
- `A`：associativity，`f(f(a,b),c)=f(a,f(b,c))`；
- `D`：distributivity（只有在 A 能稳定训练时才加入）。

对查询 `q`，定义最小见证集合：

`W_L(q,S) ⊆ S`

使得 `S ∪ {L} ⊨ f(q)`；`k_L(q)=|W_L(q)|`。

对反例，定义最小反例见证：

`C_L ⊆ S`

使得 `S ∪ C_L ⊨ ¬L`；`c_L=|C_L|`。

粗略的见证成本：

| 律 | 定律应用的最小事实数 `k_L` | 最小反例事实数 `c_L` |
|---|---:|---:|
| Commutativity | 1 | 2 |
| Identity（给定候选 e） | 1–2 | 1 |
| Associativity | 3 | 4 |
| Distributivity | 4–5 | 6+ |

注意：这里把“应用律”和“证伪律”分开。原来的 `law inertia` 把两者混在一起，容易被 SRE/DeltaLogic 撞上；新主线只把反例作为第二个实验面。

### 2.3 见证分散度

把 `W_L(q,S)` 的事实按它们在上下文中的位置排序：

`p_1 < p_2 < ... < p_k`

定义分散度：

`d_L(q) = max_i (p_{i+1} - p_i - 1)`

也就是相邻见证事实之间最多夹了多少个非见证事实。

控制方式：

- 总事实数固定；
- 见证事实的 multiset 固定；
- 查询位置固定；
- 只改变 `d_L`；
- 训练集包含 `d=0,1,2` 的混合，测试 `d=4,8` 的外推；
- 另设一个“随机排列”测试，在同一 multiset 上比较 blocked vs interleaved。

### 2.4 规范基线

在均匀先验下：

`P(f | S) ∝ 1[f consistent with S]`

`P(f(q)=z | S) = sum_{f: f(q)=z, f consistent with S} P(f | S)`

性质：

- 若 `L` 精确成立且 `S` 足以由 `L` 推出 `q`，则 `P(f(q)=A_L(q)|S)=1`；
- 若 `S` 含有一个完整的 `¬L` 见证，则所有满足 `L` 的 `f` 后验为 0；
- 对事实顺序做任意排列，后验完全不变。

这给出一个非常干净的对照：

> **Bayes 对顺序不变；如果模型对顺序敏感，它就不是在做一个全局律推断。**

`n=3` 时可以枚举全部 `3^9=19683` 个运算，精确算 posterior。`n=4` 时全枚举太大，可用 group table + 一次/两次 cell mutation 的受限 hypothesis family，或用 MCMC 近似；主实验先用 `n=3` 做规范检查，再用 `n=4` 做现象扩展。

### 2.5 主要指标

对查询集合：

- `U_L`：模型给“律推导答案”的概率质量；
- `U_Bayes`：精确 Bayes 给同一答案的概率；
- `Δ_order = U_L(blocked) - U_L(interleaved)`；
- `R_L`：在加入最小反例后，模型仍给律答案的概率质量；规范值应为 0；
- `copy_acc`：可直接复制事实的查询准确率；
- `ood_acc`：既不能复制也不能用律推出的查询准确率。

关键不是总 accuracy，而是 **law-use 的条件概率**。否则 copy 和频率会掩盖问题。

---

## 3. 假设

### H1：见证成本主效应

在 exact-law、低分散度、coverage 匹配时，律使用率随 `k_L` 增大而下降：

`U_C > U_I > U_A`（或至少 `U_C,U_I > U_A`）。

这条是“现象复现 + 精确定义”，不是最终卖点。

### H2：见证分散度主效应与交互

固定 `L`，只增大 `d_L`：

- `C` 的下降应较小；
- `A` 的下降应较大；
- `L × d` 交互显著。

预测形式：

`U_L(d) ≈ σ(α_L - β_L * d)`

且 `β_A > β_C`。

如果只看总 accuracy，可能会被 query difficulty 混淆；所以主分析用 `U_L` 和 matched controls。

### H3：反例也受 bind 成本影响

加入一个最小反例 `C_L`：

- Bayes 的律后验立即变 0；
- 模型不一定。
- 反例 witness 越分散，模型越可能把反例当成局部噪声，而不是撤销整条律；
- 该效应在 `A` 上应强于 `C`。

这不是主贡献，而是 H2 的第二个验证面。

### H4：深度 vs 宽度

在参数量、训练 token 数、数据分布匹配时：

- 4 层模型在高 `d_L`/高 `k_L` 条件上应优于 2 层；
- 单纯加宽不应消除分散度惩罚；
- 预测交互：`depth × d` 为正，`width × d` 接近 0。

这是机制 claim，不是“更深一定更好”的空话。若 H4 不成立，论文降级为现象 + benchmark。

### H5：显式中间见证（CoT / witness packing）

两种干预：

1. CoT：让模型先输出中间乘积，再输出答案；
2. witness packing：推理时把同一 multiset 的见证事实排在一起。

预测：

- CoT 和 witness packing 都能降低高分散度的 `A` gap；
- 只加一个显式 `law: associativity` token，不够；它只告诉模型“该用哪条律”，不解决绑定；
- 若显式 law token 就能修复，说明问题在律选择；若不能，说明问题在见证绑定。这个对比很有信息量。

---

## 4. 最小实验设计

### E0：数据与 Bayes sanity check（不训练模型）

- `n=3`，枚举全部 19683 个运算；
- 生成 exact-law / false-law 查询；
- 验证：
  - exact-law 下 `U_Bayes=1`；
  - 加入完整反例后 `U_Bayes=0`；
  - 任意排列事实，`U_Bayes` 不变；
  - copy 查询、law 查询、OOD 查询的 coverage 比例匹配。

**预测**：枚举层面应完全符合，若有 bug 立刻发现。这个实验只花几秒，是后续所有实验的守门员。

### E1：witness cost / dispersion sweep

| 变量 | 取值 |
|---|---|
| `n` | 4 主实验；3 做精确 Bayes 复现 |
| 律 | C, I, A |
| `k_L` | 由律决定（1, 1–2, 3） |
| `d_L` | 0, 1, 2, 4, 8 |
| 总事实数 | 固定，例如 24 |
| 查询类型 | `T_law`、`T_copy`、`T_out` |
| 模型 | 2 层/4 层，width 64/96 |
| 训练分布 | `d=0,1,2` 混合；测试 `d=4,8` 外推 |
| seeds | 3（pilot）；正式实验 5 |

每个 run 用固定长度序列、短上下文、小模型；目标是在笔记本 GPU 上几秒到几十秒完成一次训练，CPU 上也能在几分钟内跑完 pilot。

**主要图**：`U_L` 对 `d_L` 的曲线，按律分组；Bayes 是水平线 1（exact-law）。

### E2：最小反例与修订

- 在同一 `S` 中加入一个最小 `¬L` 见证；
- 控制 `c_L` 和反例 witness 的分散度；
- 比较 `c=0` 与 `c=1` 的总事实数、正例数、query 类型、token 数完全匹配；
- 记录 `R_L`（模型给律答案的概率）和 `1-R_L`（撤销率）；
- 加一个“无关事实”控制：总事实数相同，但不构成反例。

**预测**：

- Bayes 的 `R_L=0`；
- 模型在 `C` 上明显撤销，在 `A` 上撤销不足；
- 反例被 interleave 后，`A` 的撤销率进一步下降。

### E3：深度 / 宽度 / CoT

- 2L×96 vs 4L×64（近似匹配参数量）；
- 2L×64 vs 2L×96（宽度控制）；
- CoT：先输出中间乘积；
- 显式 law token：只告诉模型律名；
- witness packing：同一 multiset，把见证排在一起。

**预测**：

- 4L 在高分散度的 `A` 上优于 2L；
- width 增加不消除 `d` 惩罚；
- CoT/witness packing 修复，law token 不修复或修复很小。

---

## 5. 预先写下的预测（pilot 级别）

这些是待检验预测，不是结果。

| 编号 | 条件 | 预测 | 失败判据 |
|---|---|---|---|
| P1 | exact-law，`d=0` | `U_C ≥ 0.85`，`U_I ≥ 0.80`，`U_A ≥ 0.55` | `U_A` 接近 chance，说明任务太难；先简化 n 或增加训练预算，不硬写 |
| P2 | `C`，`d=0` vs `d=8` | `Δ_order ≤ 0.10` | 若 `C` 也大幅下降，说明不是多事实绑定，而是普通位置效应 |
| P3 | `A`，`d=0` vs `d=8` | `Δ_order ≥ 0.25` | 若无显著差异，主假设 H2 失败 |
| P4 | `A` 的 `d` 斜率 vs `C` | 交互至少 0.15 | 若只有统一 order 惩罚，没有 law × order 交互，降级 |
| P5 | 加一个最小反例，`d=0` | `C` 的 law-use 降到 ≤0.20；`A` 仍 ≥0.35 | 若两者都立刻归零，说明模型其实就是精确 Bayes，故事不成立 |
| P6 | 加一个最小反例，`d=8` | `A` 的 law-use 比 `d=0` 再高 ≥0.15 | 若反例位置无影响，H3 失败 |
| P7 | 4L vs 2L | 高分散度 `A` 的 gap 缩小 ≥0.15 | 若深度无帮助，H4 失败 |
| P8 | width 64→96 | 高分散度 `A` 的 gap 变化 <0.07 | 若宽度同样修复，说明只是容量而非绑定深度 |
| P9 | CoT vs law token | CoT 修复 ≥0.20；law token 修复 <0.08 | 若 law token 足够，问题在律选择而非见证绑定 |

这些阈值是为了让实验能“杀死自己的故事”，不是为了把结果做成显著。

---

## 6. 为什么这仍然可能是 ICML，而不是一个普通 ablation

### 6.1 直接回答 Type-II 空白

[Pattern Matching Limits 正文](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt) 把 function property-based generalization 明确列为未来工作；它只给了 Type-I coverage 的紧界。  
我们给 Type-II 一个可操作的实验定义：

> **global law = 对事实排列不变的约束；local law motif = 对 witness 布局敏感的局部模式。**

这不是“再做一个 coverage 曲线”，而是给出 coverage 之外的第二个轴。

### 6.2 解释 In-Context Algebra 的异常

[In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt) 的 associativity 只有 60.2/56.5，而 commutativity/identity 接近 100%。  
最自然的解释不是“associativity 更难”这种同义反复，而是：

- 它需要 3 个事实联合绑定；
- 在随机事实序列中，这 3 个事实天然分散；
- 模型可能只抓到了局部 1–2 个事实；
- 因此表现取决于 witness 布局，而不是律本身。

E1 可以直接把这个解释变成可测预测。

### 6.3 和 SRE / DeltaLogic 的清楚分工

- SRE：给定 history，决定 **patch vs expand**；核心是 utility / cost / horizon。
- DeltaLogic：给定 premise edit，测 **是否修订**。
- 我们：给定一条律和一个查询，测 **这条律能否被绑定到查询上**；核心是 witness cost / dispersion。

我们不主张“revision 是新的”，只主张 **revision 的可行性受律的证明结构限制**。这比再报一次 inertia 更窄，也更深。

### 6.4 机制与干预

如果 H4/H5 成立，论文不只是“现象 + benchmark”，而是：

- 现象：law-use 随 witness 成本/分散度崩；
- 规范：Bayes 应对顺序不变、反例后验为 0；
- 机制：深度/CoT 改变绑定能力；
- 干预：witness packing / CoT 修复；
- 解释：Transformer 把全局律实现成局部 motif。

这四条能组成一个完整的 ICML 故事。

---

## 7. 风险与停止规则

### 风险 1：只是普通的 context-order sensitivity

已有大量 ICL 工作说明 demonstration order 会影响性能。  
反制：主 claim 不是“order matters”，而是 **law × order interaction**，并控制同一 multiset、总长度、copy 率、训练分布；用 Bayes 的排列不变性作为规范对照。

### 风险 2：律类型和 witness 数混淆

`C` 的语义比 `A` 简单，不能只比较不同律。  
反制：固定 `A`，只改 witness dispersion；再固定 `C` 做对照；最后才比较律之间的差异。

### 风险 3：模型根本学不会 A

[In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt) 已经显示 A 只有 60% 左右。  
反制：pilot 先用 n=3 / 更短上下文 / 更多训练步；如果 `U_A(d=0)` 仍接近 chance，先做任务可行性，不把失败解释成“绑定成本”。

### 风险 4：SRE / DeltaLogic 审稿人认为增量

反制：把“反例撤销”降为 E2，不作为标题；标题和 abstract 只承诺 **witness locality / binding cost**，并在 related work 中主动承认 SRE/DeltaLogic。

### 停止规则

- E0 的 Bayes/coverage 检查不过：停止，修数据。
- E1 在 `d=0` 时连 C/I 都学不会：任务 too hard，先简化，不进入 E2。
- E1 没有 `law × dispersion` 交互，只有统一 order 惩罚：停止主故事，最多做 workshop。
- E2 显示模型在所有律上都像精确 Bayes：停止，说明没有现象。
- H4 和 H5 都不成立：降级为“witness cost 现象 + benchmark”，不硬写机制论文。
- H2/H3 成立，且 H4 或 H5 至少一个成立：进入完整 ICML 草稿。

---

## 8. 下一步

在用户确认前，**不写 `predictions.yaml`，不跑 E1，不训练模型**。

确认后按顺序：

1. 建 `research/predictions.yaml`，把上面的 P1–P9 原样冻结；
2. 写 E0 的数据/Bayes 检查；
3. 跑 E0，先看 coverage 和 Bayes 是否完全符合；
4. 只有 E0 通过，才跑 E1 的最小 pilot；
5. 每次实验前先追加预测，跑完只追加 `observed` 和 `verdict`，不回改预测。

---

## 9. 参考文献与本地正文

- [Pattern Matching Limits 正文](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt)
- [In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt)
- [Grokking Finite-Dimensional Algebra 正文](D:/Desktop/icml/research/lit/text/algebra_grokking_clean.txt)
- [When Should an In-Context Learner Expand Its Hypothesis Space? 正文](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt)
- [DeltaLogic 正文](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt)
- [In-context learning agents are asymmetric belief updaters 正文](D:/Desktop/icml/research/lit/text/asymmetric_belief_clean.txt)
- [Are LLM Belief Updates Consistent with Bayes' Theorem? 正文](D:/Desktop/icml/research/lit/text/bayes_belief_clean.txt)
- [Are LLMs classical or nonmonotonic reasoners? 正文](D:/Desktop/icml/research/lit/text/nonmonotonic_generics_clean.txt)
- [The Counterexample Game 正文](D:/Desktop/icml/research/lit/text/counterexample_game_clean.txt)
- [Can Language Models Falsify? 正文](D:/Desktop/icml/research/lit/text/can_lm_falsify_clean.txt)
- [Thought without systematicity? 正文](D:/Desktop/icml/research/lit/text/thought_without_systematicity_clean.txt)
- [When can transformers compositionally generalize in-context? 正文](D:/Desktop/icml/research/lit/text/when_comp_icl_clean.txt)
- [In-Context Learning with Hypothesis-Class Guidance 正文](D:/Desktop/icml/research/lit/text/hypothesis_class_guidance_clean.txt)
- [Selective Induction Heads 正文](D:/Desktop/icml/research/lit/text/selective_induction_heads_clean.txt)
- [HyperCube 正文](D:/Desktop/icml/research/lit/hypercube_official_jina.txt)
- [A Differentiable Measure of Algebraic Complexity 正文](D:/Desktop/icml/research/lit/text/group_structure_measure_clean.txt)
- [Cayley-Table Completion open problem 正文](D:/Desktop/icml/research/lit/text/cayley_open_problem_clean.txt)
- [Can Neural Networks Learn Small Algebraic Worlds? 正文](D:/Desktop/icml/research/lit/text/algebraic_worlds_clean.txt)

### 检索说明

- 使用 arXiv API 做标题/摘要检索，命中后下载 PDF，再用 PyMuPDF 抽取正文。
- 重点检索词：`counterexample transformer`、`belief revision`、`rule revision`、`hypothesis expansion`、`exception handling`、`associativity transformer`、`algebraic law induction`、`false identity`。
- 对 OpenReview 的部分 PDF，公开接口返回 403 challenge；这些论文只作为标题/公开元数据线索，**没有拿摘要冒充正文**。上面的实质结论均来自可读的 PDF 正文或已有的本地全文。
- 旧实验目录 `experiments/matrix_completion` 未运行、未修改。
