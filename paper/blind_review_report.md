# ICML 匿名质量对照报告

> 版本说明：本报告基于 2026-11-02 的盲审版本。2026-11-03 的修订仅调整标题、动机、文献定位、机制措辞和 limitations，未改变实验数字；未重跑盲审，因此本报告不是修订后版本的重新评分。

## 结论

- 目标会议：International Conference on Machine Learning (ICML)。
- 目标稿：匿名编号 `D`，对应 [main.pdf](D:/Desktop/icml/paper/main.pdf)。
- 本次使用三个不继承历史对话的空白评审 agent，分别担任方法/统计、领域机制和目标期刊编辑；三者彼此隔离，只读同一匿名评审包。
- 三位评审都把 `D` 排第 1；平均分 **89.0**，三人全部建议 **Minor Revision**。
- 这满足你最新指定的停止条件：排序第一即可停止继续找 idea。
- 这仍然不是 70% 中稿率。三个模拟评审不能替代真实 ICML 审稿，也没有校准证据能把排名换算成录用概率。

## 评审汇总

| 平均排名 | 匿名编号 | 稿件 | 方法/统计 | 领域机制 | 期刊编辑 | 平均分 | 建议 |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | D | 当前目标稿 | 85 | 92 | 90 | 89.0 | minor revision ×3 |
| 2 | B | What needs to go right for an induction head? | 75 | 76 | 83 | 78.0 | minor / major / major |
| 3 | A | Better & Faster LLMs via Multi-token Prediction | 74 | 74 | 84 | 77.3 | minor / major / minor |
| 4 | C | The Pitfalls of Next-Token Prediction | 69 | 77 | 82 | 76.0 | major ×3 |
| 5 | E | Learning Cognitive Maps from Transformer Representations | 66 | 70 | 78 | 71.3 | major ×3 |

三位评审的内部排序并不完全相同：

- 方法/统计：`D > B > A > C > E`
- 领域机制：`D > C > B > A > E`
- 期刊编辑：`D > A > B > C > E`

但 `D` 在三个视角中都是第 1，且平均分领先第 2 名 11.0 分。这个差距只说明本次五篇人工对照中的相对位置，不是 ICML 总体分布上的分差。

目标稿没有 P0 或 P1。三位评审合计指出 6 个 P2 和 1 个 P3，主要集中在措辞边界、外部效度和复现包，而不是核心实验失效。

## 分项位置

| 维度 | 目标稿均分 | 已发表对照中位数 | 差值 |
|---|---:|---:|---:|
| 创新性与贡献 | 20.67 | 18.50 | +2.17 |
| 技术正确性与严谨性 | 23.33 | 17.00 | +6.33 |
| 证据、验证与可复现性 | 17.67 | 14.00 | +3.67 |
| 表达与组织 | 13.33 | 12.34 | +0.99 |
| 相关性与会议匹配 | 14.00 | 13.50 | +0.50 |

优势主要来自实验设计、统计配对和边界测试。表达与会议匹配只是小幅领先，不能据此宣称论文在所有维度都强于已发表论文。

## 已发表对照集

四篇对照均为 ICML 2024 正式发表论文；私密映射已通过 `validate_comparator_set.py` 校验。

| 编号 | 年份 | 题名 | 来源 | 为什么可比 |
|---|---:|---|---|---|
| A | 2024 | Better & Faster Large Language Models via Multi-token Prediction | ICML 2024 | 训练目标与未来 token 结构对照 |
| B | 2024 | What needs to go right for an induction head? | ICML 2024 | 机制电路与 ICL 形成对照 |
| C | 2024 | The Pitfalls of Next-Token Prediction | ICML 2024 | 受控序列学习与 shortcut 对照 |
| D | 2026 | 当前目标稿 | ICML 投稿版 | 目标 open-world relational ICL 论文 |
| E | 2024 | Learning Cognitive Maps from Transformer Representations | ICML 2024 | Transformer 表示与规划对照 |

## 三位评审共同认可

- **防泄漏切分干净。** 按 canonical prompt orbit 整组留出，训练/验证/测试的 canonical-key overlap 为 0。
- **统计设计扎实。** 5 折 × 5 个重训练种子、预注册阈值、按折配对的 cluster bootstrap，并区分 confirmatory 与 post-hoc。
- **证据链不是单点。** 四接口因子、事实顺序剂量实验、final-token/query-span/mean-pooled/MLP 读出，以及 E78 方向注入共同支撑核心现象。
- **负结果没有被藏起来。** ProofWriter、controlled English、Latin square、多 token 名称和第二模型族都显示边界或反转，论文把结论限定为条件化诊断。
- **E78 的定位正确。** 它说明所测 final-state readout 不能靠一个线性方向修复，而不是证明模型内部绝不存在该信息；正文已按这个强度表述。

## 投稿前必须处理

| 优先级 | 问题 | 评审证据 | 处理状态 |
|---|---|---|---|
| P2 | “知道但不说”的措辞超过读出证据 | 盲审版本引言仍有 `know but not say`；E78 只把 UNKNOWN recall 从 0.373 提到 0.398，同时 FALSE recall 从 0.898 降到 0.851，permuted 对照还达到 0.412 UNKNOWN recall | 盲审后已改引言：只声称“所测 readout 不能可靠恢复 UNKNOWN/FALSE”，并明确反对的是简单“信号存在但被输出抑制”解释，不作电路级断言 |
| P2 | 阶段规则被外推成自然语言配方 | ProofWriter 的 UNKNOWN recall 降到 0.006，inference name maps 低于 0.04；controlled English 把优势移到 names（0.69–0.70 balanced） | 尚未完全解决。当前只能作为合成任务上的条件化诊断；若要冲更强的主会证据，需要训练前可测的绑定诊断量，并在至少一个非合成分布上预注册验证 |
| P3 | 主文没有代码、数据或一键复现入口 | 评审只能看到匿名正文，未获得 fold 文件、canonicalization 脚本、prompt、依赖和运行命令 | 已补 `README.md`、`requirements.txt` 和 `reproduce_core.ps1`；smoke 路径已在 RTX 4060 上端到端跑通，`verify` 模式已验证 18 个论文数字与完整结果 JSON 一致。匿名仓库上传仍属于投稿前操作 |

## E78 在稿件中的角色

E78 是盲审前新增的因果诊断：在保存的 seed-4 RR checkpoint 最终 pooled state 上注入 UNKNOWN-vs-FALSE 线性方向，验证集选强度，测试集评估。五折结果是负面：

| 条件 | Balanced | TRUE | FALSE | UNKNOWN |
|---|---:|---:|---:|---:|
| Base | 0.723 | 0.897 | 0.898 | 0.373 |
| Fitted direction | 0.715 | 0.897 | 0.851 | 0.398 |
| Permuted direction | 0.729 | 0.897 | 0.879 | 0.412 |

因此论文只能写“所测读出不可用”，不能写“模型内部一定没有表示”。三位评审都把措辞问题列为可修 P2，而不是 P1。

## 为什么仍不能给 70%

- 三位 reviewer 是同一模型家族的独立空白调用，不是三位独立人类审稿人；一致性能说明相对质量，不能校准录用概率。
- 评审包是统一匿名正文，没有评价完整附录、图像质量和匿名代码仓库。
- 五篇材料是人工选择的对照集，不是 ICML 投稿总体的随机样本。
- 主证据是 n=4 的合成任务；ProofWriter 和 controlled English 都显示外部迁移失败或阶段反转。
- 真实 ICML 审稿分数、领域主席判断和投稿年份分布都没有进入本次数据；把 89.0 分映射成 70% 只能是猜测。

**当前能成立的结论**：论文在本次两轮、五篇对照的相对质量评估中稳定第一，三位模拟评审均建议小修；但“70% 中稿率”没有证据支持。继续堆实验不能自动把这个数字变成可校准的概率，真实人类审稿或带决策标签的校准样本才是缺失的环节。

## 盲审与版本限制

- 这是模拟评审，不是 ICML 正式同行评审，也不是投稿裁决。
- 本次盲审针对加入 E78 后、最终措辞和复现附录修改前的版本。盲审后改了引言一处措辞、`representation failure` 一处措辞，并加入 `README.md`、`requirements.txt`、`reproduce_core.ps1` 和对应附录命令；没有新增或删除实验。
- 最终 PDF 与评审版本存在文字/附录差异；最终稿为 19 页，评审包为 18 页正文范围。
- 排名第一不等于录用，排名第一也不证明 70% 中稿率。

## 文件

- [最终论文](D:/Desktop/icml/paper/main.pdf)
- [匿名评审包](D:/Desktop/icml/paper/blind_review_room)
- [评审任务](D:/Desktop/icml/paper/blind_review_room/REVIEW_TASK.md)
- [方法/统计评审 JSON](D:/Desktop/icml/paper/reviewer_1.json)
- [领域机制评审 JSON](D:/Desktop/icml/paper/reviewer_2.json)
- [期刊编辑评审 JSON](D:/Desktop/icml/paper/reviewer_3.json)
- [机器汇总](D:/Desktop/icml/paper/review_summary.json)
- [机器汇总 Markdown](D:/Desktop/icml/paper/review_summary.md)
- [来源映射（私密）](D:/Desktop/icml/paper/private_mapping.csv)
- [上一轮盲审归档](D:/Desktop/icml/paper/archive_pre_e78)
