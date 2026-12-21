# 70% 中稿目标的停损审计

日期：2026-11-02

## 结论

当前材料可以支持一篇“受控诊断型”ICML 论文，但**不能支持有证据的 70% 主会中稿率**。因此对这个数字目标执行停损：不再通过增加实验或调整盲审措辞来追求一个无法校准的概率。

## 已验证的东西

- 论文稿：`paper/main.pdf`，19 页，0 编译错误、0 未定义引用、0 Overfull。
- 主实验：5 折 × 5 种子四接口 factorial；canonical prompt orbit 切分，训练/验证/测试 overlap 为 0。
- 机制证据：E57/E61 跨种子、跨位置、线性与 MLP 探针；E62 剂量响应；E78 final-state 方向注入。
- 负结果：E78 未超过 component-permuted 对照；ProofWriter 和 controlled English 显示外部边界，论文没有藏起来。
- 复现：`reproduce_core.ps1 -Mode smoke` 已跑通 E49→E57→E62→E78；`-Mode verify` 已验证 18 个论文关键数字与完整结果 JSON 一致。
- 文献：Dutta、Ansari、Zhou、Fang、Chen、Lawrence 的关键断言已在本地正文中核对，记录于 `research/lit/CLAIMS.md`。
- 匿名对照：三位空白评审（方法、领域、编辑）都把目标稿排第 1；平均 89.0，三人均建议 Minor Revision，无 P0/P1。

## 为什么这仍不是 70%

1. 三位 reviewer 是同一模型家族的模拟调用，不是独立人类审稿人。
2. 评审只读统一匿名正文，没有真实 ICML 审稿分数、领域主席判断和投稿总体分布。
3. 主证据是 n=4 的合成任务；ProofWriter 不修复 UNKNOWN，controlled English 把优势移到 names。外部效度仍是实质风险。
4. 五篇对照是人工靶向选择，不能当作 ICML 总体的随机样本。
5. 把 89.0/100 或“五篇第一”映射成 70% 没有校准依据；任何具体百分比都会是编造。

## 决策

- **停止**继续用模拟盲审或新增玩具实验来追求 70%。
- **不声称**论文已有 70% 中稿率，也不把本次排名写成录用预测。
- **保留**当前论文、负结果、复现包和匿名质量报告，作为可审计的投稿基础。
- 若要把估计推到可讨论的区间，下一步必须是外部证据：真实人类审稿、至少一个非合成正例，或带决策标签的校准样本；不是再改一句摘要。

## 相关文件

- [最终论文](D:/Desktop/icml/paper/main.pdf)
- [三评审质量报告](D:/Desktop/icml/paper/blind_review_report.md)
- [机器汇总](D:/Desktop/icml/paper/review_summary.md)
- [复现入口](D:/Desktop/icml/reproduce_core.ps1)
- [文献断言审计](D:/Desktop/icml/research/lit/CLAIMS.md)
- [E78 预注册](D:/Desktop/icml/research/E78_PREREGISTRATION.md)
