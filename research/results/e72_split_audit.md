# E72 split audit

## Current artifact

- Train file: `research/data/FOLIO/data/v0.0/folio-train.jsonl`
  - 1,004 examples
  - 340 unique `story_id` groups
  - SHA-256: `941f0f9bb6ce5425534ae846596288bca4a186a72df2c0e3b50c8ca6158e35e6`
- Validation file: `research/data/FOLIO/data/v0.0/folio-validation.jsonl`
  - 204 examples
  - SHA-256: `22a71fe9e81159192598f318fc6e0d84ad7b975a16f6b8ec2c7d967832bbd306`
- Current split code: `research/e72_folio_order.py`
  - SHA-256: `e479a8a68bc2646ff62f8446578705f06d6ba6b270efd03ebf64c7a87effd368`
- Current result: `research/results/e72_folio_order.json`
  - train 820 / val 184 / test 204
  - 68 validation story groups
  - split seed 20261104

## Anomaly

An earlier E72 run was recorded in the experiment log as train 783 / val 221.
That artifact was overwritten by the current 820 / 184 run. No command line,
script version, or git commit preserving the earlier split is available in the
workspace. The current script deterministically maps the hash above to
820 / 184.

The earlier split cannot be reconstructed from the surviving artifact. In
particular, the current script has no fold-dependent split logic, so `--fold`
cannot explain the difference. The likely causes are an earlier parser or an
earlier example-level split, but that is not verifiable from the current files.

## Decision

E72 is excluded from the paper's evidence. It is not used as a positive
transfer result, a negative transfer result, or a split-controlled external
boundary. The existing `predictions.yaml` entry already labels it unstable and
not usable as evidence. Any future FOLIO experiment must write the split
manifest, data hashes, and command line before training.
