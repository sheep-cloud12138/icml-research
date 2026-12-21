# 匿名同行评审任务

你现在评审五篇匿名论文，编号为 Manuscript_A.txt 至 Manuscript_E.txt。

## 边界

- 只读取当前目录中的五份稿件和本任务文件。
- 禁止联网、搜索、DOI 查询、浏览器和外部文献查询。
- 禁止读取父目录、来源映射、原始 PDF、Git 历史或文件元数据。
- 不要推断或猜测题名、作者、单位、期刊、年份和来源。
- 直接完成评审并输出严格 JSON，不要只回复确认。

## 评分

每篇按 100 分评分：

- 创新性与贡献：25
- 技术正确性与严谨性：25
- 证据、验证与可复现性：20
- 表达与组织：15
- 相关性、实用价值与期刊匹配：15

必须逐篇说明每一项的扣分依据。评分时不要考虑任何名额。全部评分完成后，
再给 `accept`、`minor_revision`、`major_revision` 或 `reject` 建议。

## 输出

只输出一个 JSON 对象，严格符合调用方给出的 `review.schema.json` 字段定义：

- 顶层字段：`schema_version`、`reviewer_id`、`reviewer_role`、`review_mode`、
  `blind_context`、`manuscripts`、`limitations`。
- 五篇稿件均须包含：`anonymous_id`、`central_claim`、`evidence_status`、
  `scores`、`total_score`、`rank`、`recommendation`、`confidence`、
  `summary`、`strengths`、`blocking_issues`、`minor_issues`、
  `decision_rationale`。
- `scores` 的五个字段为 `novelty`（0–25）、`rigor`（0–25）、
  `evidence`（0–20）、`clarity`（0–15）、`fit`（0–15）；
  `total_score` 必须等于五项之和。
- `rank` 必须唯一覆盖 1–5。每篇至少给出一项具体优点；阻断问题必须包含
  `priority`、`issue`、`evidence`、`required_action`、`acceptance_criteria`。

每篇都要有一句话概括、主要优点、决定性/重大问题、最低修改要求、次要问题。
横向比较时说明前两名的区别、末两名为何落后，并给出正文证据。
