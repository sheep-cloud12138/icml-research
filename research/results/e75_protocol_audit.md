# E75 protocol audit

Date: 2026-11-02

## Finding

The E75 entry in `research/predictions.yaml` is not a clean preregistration
record. Two defects were found after the first run:

1. The design line was edited from `train-per-label: 300` to `700` after the
   700/facts run. The `predictions` block itself was not edited.
2. The executable grouped templates by facts, while the design text called the
   folds "same clean prompt-orbit". The script also wrote that phrase into its
   output metadata.

## Preserved runs

- `research/results/e75_qwen_frozen_probe_700_facts_posthoc.json`: the original
  700/label run on facts groups. This is post-hoc and is not confirmation.
- `research/results/e75_qwen_frozen_probe_prereg300_prompt.json`: the
  reconstructed confirmatory setting, 300/label with whole-prompt-orbit groups.

## Confirmatory result

Five folds, common CC interface:

| condition | balanced | UNKNOWN recall |
|---|---:|---:|
| CC | 0.748 | 0.820 |
| CR | 0.814 | 0.740 |
| RC | 0.688 | 0.678 |
| RR | 0.588 | 0.350 |

The fact-order contrast remains (CR minus RR balanced 0.227
[0.102, 0.345]; UNKNOWN 0.390 [0.280, 0.533]). The absolute CC threshold and
the name-order predictions fail. The paper reports only this confirmatory run
and labels the 700/facts result as post-hoc.

## Rule going forward

The prediction text is not rewritten. New results are appended as
`audit_and_confirmatory_run`, and future preregistrations must name the group
kind explicitly in both the design and the script.
