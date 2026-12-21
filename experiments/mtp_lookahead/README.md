# MTP Lookahead Probe

This is a preregistered, single-file pilot for testing whether multi-token
prediction creates a shallow lookahead state in a tiny Transformer.

The task is an in-context Path-Star graph with two arms and four nodes per arm.
The source graph is a shuffled edge list. The model receives
`(center, endpoint)` and must recover the unknown path nodes.

## Run

```powershell
python pilot.py --arm ntp --prediction-id H1 --seed 0
python pilot.py --arm mtp --prediction-id H1 --seed 0
python pilot.py --arm mtp_drop --prediction-id H2 --seed 0

# Reverse-search control and shared-bottleneck ranking MTP:
python pilot.py --arm ntp --prediction-id H1C --prediction-file predictions_v2.json --decoy-parents 6
python pilot.py --arm mtp --prediction-id H1C --prediction-file predictions_v2.json --decoy-parents 6
python pilot.py --arm ranking --prediction-id H1R --prediction-file predictions_v3.json --decoy-parents 6

# Counterfactual endpoint and random-endpoint control:
python pilot.py --arm mtp --prediction-id H3G --prediction-file predictions_v6.json --decoy-parents 6 --steps 1000
python pilot.py --arm mtp_drop --prediction-id H3G --prediction-file predictions_v6.json --decoy-parents 6 --steps 1000 --drop-step 500
```

The script refuses to run without a frozen record in `predictions.json` and
refuses to overwrite an observed result. It writes one JSON file per run plus
an append-only `results/runs.jsonl`.

## Main measures

- `first_step_acc`: teacher-forced accuracy for the first unknown path node.
- `exact_tf_acc`: all four future nodes correct under teacher forcing.
- `first_step_ar_acc` and `exact_ar_acc`: actual autoregressive generation.
- `probes.layer1.stepN`: held-out linear decode accuracy for future path node
  `N` from the first block at the answer-start token.
- `probes.layer1.endpoint_control`: endpoint is visible in the query, so this
  measures access, not planning.
- `probes.layer1.shuffled_label`: leakage/sanity control.
- `probes.layer1.frozen_stepN`: probe fitted immediately before MTP removal and
  evaluated later without refitting.
- `paired_goal_acc`: both the original and counterfactual endpoint queries
  choose their correct first path node.
- `goal_sensitivity`: swapping to the other valid endpoint changes the first
  prediction.
- `random_control_sensitivity`: swapping to an out-of-graph node changes the
  first prediction.
- `goal_minus_control_sensitivity`: endpoint-specific sensitivity after
  subtracting generic prompt fragility.

The node chance baseline is `1 / 32 = 3.125%`.

See [REPORT.md](REPORT.md) for the interpretation and
[OBSERVATIONS.md](OBSERVATIONS.md) for the append-only result log.

## Publication package

- [MANUSCRIPT.md](MANUSCRIPT.md): full English manuscript.
- [paper.tex](paper.tex) and [paper.pdf](paper.pdf): compiled paper.
- [REVIEWER_CHECKLIST.md](REVIEWER_CHECKLIST.md): claim-to-evidence audit and
  remaining submission risks.
- [review_report.md](review_report.md): advisory five-paper quality comparison.
- [review_summary_round3.md](review_summary_round3.md): latest advisory ranking
  after the 100M+ orbit and three-seed arm-sweep evidence.
- [review_summary_round4.md](review_summary_round4.md): final advisory ranking
  after the converged 113.8M NTP/MTP scale comparison.
- [REVISION_RESPONSE.md](REVISION_RESPONSE.md): response to the blocking review
  issues.
- [SUBMISSION_GATES.md](SUBMISSION_GATES.md): explicit definition of the
  remaining A-conference gate.
- [results/final_summary.md](results/final_summary.md): automatically generated
  aggregate statistics.
- [results/paper_figure_1.png](results/paper_figure_1.png) and
  [results/paper_figure_2.png](results/paper_figure_2.png): paper figures.

The final core evidence includes a converged 113.8M-parameter orbit comparison:
NTP and MTP reach 99.5% and 99.8% exact AR accuracy, while final-block x2 probe
accuracy is 12.1% versus 90.8%. Both first-block probes remain near the 8.3%
chance level.

Regenerate the tables and figures after adding runs:

```powershell
python analyze.py
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

