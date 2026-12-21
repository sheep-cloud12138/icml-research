# ICML idea memo v2：律的证据，不等于律的使用

> 已失效：本方向已被正文证据判死，最新候选见 [ICML_IDEA_V3.md](D:/Desktop/icml/research/ICML_IDEA_V3.md)。

日期：2026-11-01  
状态：正文级文献审计完成；**尚未训练模型、尚未写 `predictions.yaml`、尚未跑实验**。  
目标：找一个能在笔记本上用极小 Transformer 快速验证、且不是已有工作换皮的 ICML 级问题。

---

## 0. 结论

### 旧主线判死

不能再写 `witness locality / 见证间距`：

- [Geometry of Contextual Relations 正文](D:/Desktop/icml/research/lit/text/geometry_contextual_relations_clean.txt) 的 Definition 3.1、Proposition 3.5 和 §D.4 明确表明：模型按 **order of mention** 寻址事实，而不是按 token distance；在把顺序和距离分离的干预里，order 的影响远大于距离。
- [REL 正文](D:/Desktop/icml/research/lit/text/relational_reasoning_rel_clean.txt) §3 已把 **Relational Complexity** 正式定义为“同时绑定并应用关系所需的最少独立实体数”，并系统控制输入规模。把 `k_L` 包装成新复杂度量会直接撞车。
- [Case-Based or Rule-Based 正文](D:/Desktop/icml/research/lit/text/case_based_rule_based_math_clean.txt) 已用干预实验说明 Transformer 做数学主要靠 case-based / subgraph matching；显式给规则可改善 length generalization。
- [DeltaLogic 正文](D:/Desktop/icml/research/lit/text/deltalogic_clean.txt) 和 [SRE 正文](D:/Desktop/icml/research/lit/text/expand_hypothesis_space_clean.txt) 已覆盖最小前提编辑、例外、噪声、漂移与假设空间扩张。泛泛的 `law inertia` 不新。

### “识别证书 vs 应用证书”也不能直接当创新

数学与学习理论里已经有标准对象：

- [Teaching dimension, VC dimension and critical sets for Latin squares 正文](D:/Desktop/icml/research/lit/text/teaching1610.txt) 第 1 节：**critical set** 就是“唯一确定一张 Latin square 的最小条目集”，并明确等价于 **minimum teaching dimension**。
- [In-Context Learning with Hypothesis-Class Guidance 正文](D:/Desktop/icml/research/lit/text/hypothesis_class_guidance_clean.txt) §3.2 已把 **label prediction** 与 **hypothesis identification** 分开，并用 optimal teaching set 评估后者。
- 预印本 [Finite Certificates for In-Context Determinacy 正文](D:/Desktop/icml/research/lit/text/special_2606.07623.txt) §4.2 已定义 **query teaching dimension** 和 pair-separator certificate。它虽未做代数律，但说明 certificate / teaching set 的语言本身不是新贡献。

所以：**不要再把“certificate”当标题或核心卖点。**

### 仍然值得做的窄问题

> **Transformer 能从部分运算事实中归纳出一个函数的全局代数律，并在查询没有局部见证时使用它吗？**

更具体地说，把两件事正交拆开：

- **律的证据**：上下文里有多少事实支持“这个二元运算满足律 L”；
- **局部见证**：查询本身是否有一个直接匹配的事实，或只差一次交换/代入就能匹配的事实。

核心假设：

> 模型可能能识别一条律，却不能把这条律用于没有局部见证的查询；也就是说，**律的知识是惰性的，行为仍被局部见证门控**。

这不是旧的“间距”故事，也不是新的 binding 复杂度；它直接问 Pattern Matching Limits 留下的 **Type-II function-property generalization** 是否真的发生。

---

## 1. 正文证据与撞题边界

| 论文 | 正文实际做了什么 | 对本 idea 的约束 |
|---|---|---|
| [Pattern Matching Limits 正文](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt) | §9.2 把 **Type-II function property-based generalization** 列为未来工作，明确例子是 commutativity、input irrelevance，以及“global properties hold across all inputs”。Type-I coverage 则已有紧的 sample complexity。 | 这是最直接的空白声明。但论文只给 taxonomy，不是我们的方案；必须给出比“Type-II 还没做”更强的结果。 |
| [In-Context Algebra 正文](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt) | §4 的 `Dcommute` 明确要求上下文里已经出现“交换后的事实”；`Didentity` 要求已有事实揭示 identity；`Dassociate` 要求给出可组合的三条事实。报告 Dcommute 99.0%、Didentity 100%、Dassociate 60.2/56.5%。 | 它测的是**有局部见证时的律使用**，不是“只有律证据、没有局部见证”的推广。这是我们的切入口。 |
| [Unraveling Arithmetic 正文](D:/Desktop/icml/research/lit/text/unraveling_arith_clean.txt) | 构造 +、⊕（满足交换/单位元）与 ⊖、⊳、⊲（不满足）训练模型，测试未见输入；声称模型能学到 commutativity/identity，并给出特定权重下的构造性解释。 | **Type-II 并非完全做不到**；在权重层面已有正例。因此不能写“Transformer 不会性质泛化”，只能问 **in-context / higher-order law inference** 的条件。 |
| [Case-Based or Rule-Based 正文](D:/Desktop/icml/research/lit/text/case_based_rule_based_math_clean.txt) | 用干预实验区分 case-based 与 rule-based；结论是 Transformer 主要做 case-based / subgraph matching；RFFT 显式给规则后 length generalization 显著改善。 | 如果我们的结果只是“模型靠局部匹配”，会撞这篇。必须把 **律识别 readout** 和 **律应用 readout** 分开，找出 dissociation，而不是重复“case-based”。 |
| [Hypothesis-Class Guidance 正文](D:/Desktop/icml/research/lit/text/hypothesis_class_guidance_clean.txt) | §3.2 定义 label prediction 与 hypothesis identification；用 optimal teaching set 测 hypothesis identification。 | “识别 vs 应用”这个宽泛二分已有先例。我们的新增必须是：识别对象是**函数的全局律**，且应用查询**没有局部见证**。 |
| [Finite Certificates 正文（预印本）](D:/Desktop/icml/research/lit/text/special_2606.07623.txt) | §4.2 形式化 finite deterministic task family、pair-separator certificate、query teaching dimension；§5 做 finite-field linear tasks。 | certificate / teaching dimension 不是新词。不能把数学定义当贡献；最多引用为规范框架。 |
| [Localizing TR/TL 正文](D:/Desktop/icml/research/lit/text/localizing_task_recognition_learning_clean.txt) | 把 ICL 分为 Task Recognition（识别标签空间）与 Task Learning（学文本-标签映射），并定位到不同 attention heads。 | “识别/应用可分离”本身不新；必须换成“律级识别/律级使用”，并用代数任务证明不是 label-space recognition。 |
| [REL 正文](D:/Desktop/icml/research/lit/text/relational_reasoning_rel_clean.txt) | §3 定义 Relational Complexity；控制实体数后，性能随同时绑定的独立实体数单调下降；test-time compute 也救不回来。 | 不能再把“需要绑定几个事实”当新 measure。我们的自变量应是 **law evidence** 与 **local witness**，不是 binding 数。 |
| [Geometry 正文](D:/Desktop/icml/research/lit/text/geometry_contextual_relations_clean.txt) | Definition 3.1、Proposition 3.5、§D.4：事实按 order of mention 寻址，不是按 token distance；顺序和距离分离时 order 胜出。 | 旧 H2/P2–P4/P6 失效。不能承诺 distance/dispersion 主效应。 |
| [Algebraic Worlds 正文](D:/Desktop/icml/research/lit/text/algebraic_worlds_clean.txt) | 训练 MLP/Transformer 预测群运算，用 probing、OOD identity accuracy 等找 commutativity / identity / subgroup 的痕迹；commutativity 有迹象，identity 没稳定探到。 | 说明“权重里有律”与“行为会用律”不是同一件事；支持我们做 readout dissociation，但它不是 in-context law induction。 |
| [Critical sets / teaching dimension 正文](D:/Desktop/icml/research/lit/text/teaching1610.txt) | 第 1 节：critical set = 唯一确定 Latin square 的最小条目集；等价于 minimum teaching dimension；还研究 VC/recursive teaching dimension。 | “最小识别集”有标准数学前身。我们不能再把它包装成新数学对象。 |
| [Property Induction Framework 正文](D:/Desktop/icml/research/lit/text/property_induction_neurallm_clean.txt) | 研究概念-属性归纳（robins → sparrows），是类别/语义属性，不是函数全局律。 | “property induction”这个词已被占用；标题要明确写 **function law**，避免混淆。 |

### 目前能说的“空白”是什么

在已读正文里，没有发现同时做到以下三点的论文：

1. 用部分二元运算表，要求模型从事实中归纳函数的全局代数律；
2. 把 **律的证据** 与 **局部见证** 正交操纵；
3. 同时测 **律识别** 与 **无见证律应用**，并用 declared finite hypothesis class 的 exact Bayes 作规范基线。

这仍只是“当前检索结果”，不是“已证明无人做过”。下一轮必须用精确短语继续查：

```text
"function property-based generalization"
"law identification" "law application" transformer
"partial operation table" transformer
"algebraic law" "in-context learning"
"property inference" "in-context" function
"higher-order rule induction" language model
```

---

## 2. 形式化问题

### 2.1 输入

固定小载体 `X = {1,...,n}`，`n=3` 或 `4`。隐藏一个二元运算：

```text
f: X × X -> X
```

上下文给出部分运算表：

```text
S = {(a, b, f(a,b))}
```

留一个未观测格子 `q=(u,v)`，要求模型输出 `f(u,v)`。

### 2.2 律家族

先用四个可实现、可精确枚举的律：

1. **Idempotence**：`f(x,x)=x`
2. **Identity**：存在 `e`，对所有 `x`，`f(e,x)=f(x,e)=x`
3. **Associativity**：`f(f(x,y),z)=f(x,f(y,z))`
4. **Input irrelevance**：`f(x,y)=g(x)`（第二个参数不影响输出；需要从表里学到一个未言明的 `g`）

Commutativity 单独做**二元律验证**任务，而不是强行做值补全：

- 查询：“这对未观测的 `(a,b)` 是否满足 `f(a,b)=f(b,a)`？”
- 这样律本身能给出答案，且不需要假设一个未观测的交换事实。

### 2.3 两个正交变量

**律证据 `E`**：上下文中支持律 `L` 的独立事实数量/强度。保持总事实数、查询、载体大小和 token 数不变，用无关但同分布的填充事实匹配。

**局部见证 `W`**：查询是否有一个直接匹配的事实，或只差一次律步骤就能匹配的事实。

- `W=1`：例如查询 `f(a,a)`，上下文已有 `f(a,a)=a`；或查询 `f(b,a)`，已有 `f(a,b)=c` 且使用交换律。
- `W=0`：查询没有直接匹配；只能靠 `L` 加其他事实推导。

四格设计：

```text
             W=0                 W=1
E=high    law-only            law + witness
E=low     neither             witness-only
```

这不是“证书”定义，而是**行为条件**；避免把标准 teaching set 换个名字。

### 2.4 规范基线

不要声称“对所有有限 magma 的 exact Bayes”。正确写法是：

> 在一个**明确声明的有限假设类** `H` 上计算 exact posterior。`H` 包含若干律家族及其对应的运算；先验、载体大小和观测模型都写死。

如果 `H` 的所有运算都满足同一律，问题退化成普通补全；因此必须让 `H` 至少包含：

- 满足 `L` 的运算；
- 不满足 `L` 但在 `S` 上与 `L` 一致的运算。

这样才能区分“证据真的支持律”与“数据恰好没有反例”。

---

## 3. 可证伪假设

### H1：局部见证门控（主假设）

在 `E=high, W=0` 时，模型的查询准确率显著低于 `E=high, W=1`；而仅提高 `E`、不增加 `W` 带来的提升很小。

如果 H1 成立，现象不是普通的 context length / order 效应，而是 **law evidence 不能替代 local witness**。

### H2：律识别与律应用的分离

让模型同时做两个 readout：

- **Law ID**：从 `S` 预测律 `L`；
- **Law Use**：用 `L` 回答查询。

预测：在高证据条件下，Law ID 可以明显高于 Law Use；即模型可能“说得出律”，但“不会用律”。

这是本 idea 最有 ICML 价值的结果。若 Law ID 与 Law Use 同步，则只是普通任务难度，不值得写。

### H3：律类型不对称

预测：

- Idempotence / input irrelevance：更容易出现无见证应用，因为律可以在单点上直接实例化；
- Identity：中等，依赖对 `e` 的全局识别；
- Associativity：最难，因为需要把多个事实组成一个证明链。

这个排序不能只由 REL 的 binding 数解释；要控制每个条件的证明长度/事实数，才能说是律本身的效果。

### H4：不是 Bayes 不确定性

在 exact posterior 已经接近确定的条件下（例如 `P(L|S) > 0.95`），模型仍然在 `W=0` 上失败。

如果模型失败只发生在 posterior 本身低的情况下，则现象是合理的信念不足，不是“律知识惰性”。

### H5：显式律提示或 witness-free 训练能部分修复

预测：

- 在 prompt 中显式写出律名/公式，能提高 Law Use，但不一定提高跨律迁移；
- 训练集中加入 `W=0` 的律应用例子，能显著提高同律表现；
- 若只在 `W=1` 上训练，模型会把律学成检索模板，而不是全局约束。

这部分与 RFFT 的动机相近，但对象是**函数律**而不是算术步骤；必须做跨律/跨运算迁移，才能区分。

---

## 4. 最小实验计划（尚未运行）

### E0：数据与 posterior sanity check（不训练）

- 枚举 `n=3` 的运算/律家族；
- 检查每个 `(S,q,L)` 是否：
  - 查询在 `H_L` 下唯一；
  - `W=0` 与 `W=1` 的条件确实正交；
  - exact posterior 能区分“证据强”与“证据弱”；
- 若 `n=3` 太简单，扩到 `n=4` 的受限律家族。

**停止规则**：若大量 `W=0` 查询在 `H_L` 下本来就不唯一，改写数据，不训练。

### E1：tiny Transformer 的四格实验

- 2 层、4 head、`d_model=64` 左右；字符级/符号级 token；
- 输入：部分表 + 查询；
- 输出：答案 token；
- 四格 `E×W`，每格同 token 数、同事实数、同答案分布；
- 多 seed，报告均值与置信区间。

**单次训练目标**：小数据、短序列，单卡/CPU 秒级到分钟级；先做 `n=3`，确认现象再扩 `n=4`。

### E2：Law ID readout

- 同一编码器，加一个律分类头；
- 或让模型先生成律名，再回答查询；
- 比较 Law ID 与 Law Use 的条件准确率；
- 关键不是“律分类很高”，而是**高 ID、低 Use** 的 dissociation。

### E3：机制与干预

- 注意力/激活干预：区分“查询匹配头”和“律证据整合头”；
- 显式律提示 vs 隐式证据；
- 训练分布消融：只用 `W=1` 训练 vs 混合 `W=0/W=1`；
- 跨律迁移：在 idempotence 上训练，测 input irrelevance / identity。

### E4：Commutativity 的律验证

单独做二元判断任务，避免“交换事实就是局部见证”的混淆：

- 上下文给若干已观测对及其对称性；
- 查询一个未观测对的等式是否成立；
- 正交操纵证据数量与是否存在直接见证。

---

## 5. 预先写下的定性预测

下面是实验前的研究预测，不是实验结果：

1. `E=high, W=1` 应显著高于 `E=high, W=0`；若差距很小，主假设不成立。
2. `E=high, W=0` 应高于 `E=low, W=0`，但提升幅度应小于加一个 `W=1`；若单纯增加证据就能大幅提升，说明模型会做无见证律应用，旧故事需改写。
3. Law ID 在高证据条件下应高于 Law Use；若两者同步，dissociation 不成立。
4. Associativity 的 `W=0` 应用应最难；idempotence / input irrelevance 应最容易。
5. 显式律提示应主要改善 Law Use，而不一定改善 Law ID；若两者都无变化，提示没有进入计算。

只有在 E0 通过、E1/E2 出现稳定的 `W` 主效应或 ID/Use dissociation 后，才值得进入机制实验。

---

## 6. 为什么这可能够 ICML

不是因为“又做了一个 algebra benchmark”，而是因为它可能给出一个清楚的经验法则：

> **模型可以把一条律识别为数据中的全局模式，却仍然只在使用局部见证时才会执行它。**

如果这个 dissociation 在多条律、多个 seed、多个小模型上稳定，并且 exact posterior 排除了“证据不足”的解释，那么它同时连接：

- Pattern Matching Limits 的 Type-II 空白；
- Case-Based/Rule-Based 的规则使用问题；
- Hypothesis-Class Guidance / TR-TL 的识别-应用分离；
- 代数结构学习与机制可解释性。

反过来，如果模型在 `W=0` 上也能按 posterior 使用律，那就是一个正面结果：Type-II 在 in-context 下成立；论文应转向“哪些律可被无见证使用”的边界，而不是“模型不会用律”。

---

## 7. 风险与停止规则

### 风险 1：只是 Case-Based/Rule-Based 的重复

反制：主结果必须是 **Law ID vs Law Use 的 dissociation**，而不是“模型靠局部匹配”。若只有后者，停止。

### 风险 2：只是 REL 的 binding 数

反制：固定每个条件的证明长度、事实数和查询 arity，只改“是否有局部见证”和“律证据强度”。若效果完全由 binding 数解释，停止。

### 风险 3：exact Bayes 不唯一

反制：E0 先筛查询；只保留在声明假设类下 posterior 接近确定的样本。不能拿“模型没学会”冒充“律知识惰性”。

### 风险 4：任务太难，模型连 Law ID 都学不会

反制：先做 `n=3`、单律、短上下文；Law ID 达不到明显高于 chance，就不进入主实验。

### 风险 5：结果只在小模型上成立

反制：至少换 2 种宽度/深度、2 个 seed 组；如果时间允许，用一个小型预训练模型做 zero-shot 复核。但 ICML 主张应明确限定为“controlled tiny Transformer”。

---

## 8. 下一步（等待确认）

在用户确认前：

- 不写 `research/predictions.yaml`；
- 不跑 E0/E1；
- 不训练模型；
- 不把旧 memo 的 H2/H3/P2–P4/P6 当作有效假设。

确认后按顺序：

1. 把本 memo 的 H1–H5 和 E0–E4 冻结成预测文件；
2. 先跑 E0，只做数据/后验检查；
3. E0 通过后，再跑最小 E1/E2；
4. 每次实验前追加预测，跑完只追加 observed/verdict，不回改预测。

---

## 9. 证据等级说明

本 memo 的实质判断均来自本地可读正文，而不是只看摘要：

- 正文已读：Pattern Matching Limits、In-Context Algebra、REL、Geometry、Case-Based/Rule-Based、Hypothesis-Class Guidance、TR/TL、Task Schema/Binding、Variable Binding、Algebraic Worlds、Unraveling Arithmetic、DeltaLogic、SRE、Critical Sets/Teaching Dimension。
- 预印本正文已读：Finite Certificates for In-Context Determinacy（arXiv:2606.07623）。
- 仅作背景、未用于核心撞题判断：Property Induction Framework、Latent Taxonomies（概念属性归纳，不是函数律）。

### 关键本地正文

- [Pattern Matching Limits](D:/Desktop/icml/research/lit/text/pattern_matching_limits_clean.txt)
- [In-Context Algebra](D:/Desktop/icml/research/lit/text/in_context_algebra_clean.txt)
- [REL](D:/Desktop/icml/research/lit/text/relational_reasoning_rel_clean.txt)
- [Geometry of Contextual Relations](D:/Desktop/icml/research/lit/text/geometry_contextual_relations_clean.txt)
- [Case-Based or Rule-Based](D:/Desktop/icml/research/lit/text/case_based_rule_based_math_clean.txt)
- [Hypothesis-Class Guidance](D:/Desktop/icml/research/lit/text/hypothesis_class_guidance_clean.txt)
- [Localizing TR/TL](D:/Desktop/icml/research/lit/text/localizing_task_recognition_learning_clean.txt)
- [Algebraic Worlds](D:/Desktop/icml/research/lit/text/algebraic_worlds_clean.txt)
- [Unraveling Arithmetic](D:/Desktop/icml/research/lit/text/unraveling_arith_clean.txt)
- [Critical Sets / Teaching Dimension](D:/Desktop/icml/research/lit/text/teaching1610.txt)
- [Finite Certificates（预印本）](D:/Desktop/icml/research/lit/text/special_2606.07623.txt)
