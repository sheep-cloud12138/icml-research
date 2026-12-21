# Auto Research Paper Quality Comparison

## Conclusion

Target venue: International Conference on Machine Learning (ICML).

Round 1 was frozen before the final theorem, multi-seed head-ablation, and
corrected-RITF revisions. Round 2 uses the same frozen comparator set and
reviewer roles on the revised target. Round-1 files are retained unchanged.

Round 1 ranked the target **4th–5th**. After the revision, Round 2 places it
**4th of 5** under both reviewer roles, still with **Major Revision**. This is a
human-reference quality comparison, not a submission decision or acceptance
probability.

## Review Summary

| Rank | ID | Manuscript | Method reviewer | Domain reviewer | Mean | Recommendation |
|---:|---|---:|---:|---:|---:|---|
| 1 | C | NTP shortcut analysis | 91 | 90 | 90.5 | Accept |
| 2 | B | Induction circuit formation | 90 | 88 | 89.0 | Accept |
| 3 | A | Multi-token prediction at scale | 88 | 87 | 87.5 | Accept |
| 4 | E | Cognitive maps for planning | 85 | 82 | 83.5 | Accept |
| 5 | D | Target manuscript | 78 | 76 | 77.0 | Major Revision |

### Round 2 after revision

| Rank | ID | Method reviewer | Domain reviewer | Mean | Recommendation |
|---:|---|---:|---:|---:|---|
| 1 | C | 91 | 90 | 90.5 | Accept |
| 2 | B | 90 | 88 | 89.0 | Accept |
| 3 | A | 88 | 87 | 87.5 | Accept |
| 4 | D | 86 | 85 | 85.5 | Major Revision |
| 5 | E | 85 | 82 | 83.5 | Accept |

### Round 3 after scale and arm-sweep replication

| Rank | ID | Method reviewer | Domain reviewer | Mean | Recommendation |
|---:|---|---:|---:|---:|---|
| 1 | C | 91 | 90 | 90.5 | Accept |
| 2 | B | 90 | 88 | 89.0 | Accept |
| 3 | D | 89.5 | 87.5 | 88.5 | Major Revision |
| 4 | A | 88 | 87 | 87.5 | Accept |
| 5 | E | 85 | 82 | 83.5 | Accept |

### Final advisory round after converged 113.8M scale

| Rank | ID | Method reviewer | Domain reviewer | Mean | Recommendation |
|---:|---|---:|---:|---:|---|
| 1 | D | 91.5 | 90.5 | 91.0 | Minor Revision |
| 2 | C | 91 | 90 | 90.5 | Accept |
| 3 | B | 90 | 88 | 89.0 | Accept |
| 4 | A | 88 | 87 | 87.5 | Accept |
| 5 | E | 85 | 82 | 83.5 | Accept |

The target is not in a score tie with the published comparison set.

## Target Position

- Best rank: 4
- Worst rank: 5
- Recommendation: Major Revision from both roles
- Main strength: the identification protocol and multi-seed causal controls
- Main blocker: scale evidence and exact external-baseline fidelity

## Score Gap to Published Comparators

| Dimension | Target mean | Comparator median | Difference | Interpretation |
|---|---:|---:|---:|---|
| Novelty and contribution | 19.50 | 21.25 | -1.75 | The audit protocol is useful but must be differentiated from prior MTP shortcut work |
| Technical rigor | 18.50 | 22.00 | -3.50 | Scale and baseline execution remain incomplete |
| Evidence and reproducibility | 13.00 | 17.50 | -4.50 | Largest gap: no converged 100M+ or natural-language result |
| Presentation | 13.00 | 13.25 | -0.25 | Already close to the comparison set |
| Venue fit | 13.00 | 14.00 | -1.00 | Clearly in scope, but narrower empirical coverage |

After revision, the gaps are -0.25 novelty, -0.50 rigor, -2.50 evidence,
+0.75 presentation, and 0.00 venue fit. Evidence completeness is now the
dominant remaining weakness.

After Round 2 was frozen, a converged 113.8M orbit comparison was added. It
strengthens the output-local claim at 100M+ scale but does not remove the
remaining Path-Star/natural-language scale caveat. Scores are not retroactively
adjusted.

Round 3 incorporates the converged 113.8M two-seed result and the three-seed
arm sweep. It places the target at rank 3 of 5. The remaining advisory gate is
Path-Star 100M+ or natural-language validation; both reviewers still recommend
Major Revision rather than acceptance.

The final round narrows the unresolved issue to external validity: the
output-local claim is scale-validated, while Path-Star routing is explicitly
scoped to 1.25M. With that scope stated, both reviewer roles place the target
first and recommend Minor Revision. This remains an advisory comparison, not an
acceptance prediction.

## Shared Strengths

Both reviewer roles recognized:

- The paired-goal swap is a direct test of goal conditioning.
- The random endpoint control separates useful goal information from generic
  prompt fragility.
- Activation interventions add causal evidence beyond linear probing.
- The local-policy formula turns a qualitative shortcut into a quantitative
  prediction.
- MTP removal distinguishes local-action inertia from route inertia.

## Blocking Revisions

| Priority | Problem | Evidence | Required action |
|---|---|---|---|
| P0 | No converged large-model result | 120.8M attempts are underfit | Complete a converged 100M+ or natural-language core comparison |
| P1 | RITF fidelity | Corrected head follows the architecture but not the full data/tokenization pipeline | Use official code or label the result as a boundary experiment |
| P1 | Novelty positioning | Structural MTP shortcuts are already reported | Lead with the counterfactual/causal identification contribution and output-local finding |
| P1 | Independent review isolation | Two roles lacked technically separate contexts | Treat ranking as advisory; repeat with truly independent reviewers if available |

## Comparator Set After Unblinding

| ID | Year | Paper | Venue |
|---|---:|---|---|
| A | 2024 | Better & Faster Large Language Models via Multi-token Prediction | ICML / PMLR 235 |
| B | 2024 | What needs to go right for an induction head? | ICML / PMLR 235 |
| C | 2024 | The Pitfalls of Next-Token Prediction | ICML / PMLR 235 |
| D | 2026 | Local Action Coverage Is Not Lookahead (target) | ICML submission candidate |
| E | 2024 | Learning Cognitive Maps from Transformer Representations for Efficient Planning | ICML / PMLR 235 |

## Limitations

- The comparator set is manually selected and is not a random ICML sample.
- The task is conference review, so the skill's journal wording is interpreted
  as exact-venue comparison.
- Review used anonymized text bodies only; figure quality was not compared.
- The two reviewer roles were not technically isolated in separate contexts,
  so this report must not be described as strict independent blind review.
- The ranking is not an acceptance probability.

## Files

- `blind_review_room/`: five anonymized manuscripts and review task.
- `private_mapping.csv`: source mapping, outside the review room.
- `reviewer_1.json`, `reviewer_2.json`: role-specific raw scores.
- `review_summary.json`, `review_summary.md`: automated aggregate.
