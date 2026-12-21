# 125M Scale Protocol

The local 8GB GPU can instantiate a 120.8M model, but available runs did not
provide enough uncontended steps for convergence. This protocol is frozen for a
cloud or otherwise idle GPU.

## Model

- 17 Transformer blocks
- width 768
- 12 attention heads
- FFN width 3072
- approximately 120.8M parameters
- vocabulary 41
- maximum sequence length 128

## Tasks

### Confirmatory Path-Star

- two arms, four nodes per arm
- six reverse-decoy parents
- disjoint 1M-example pool split into train/eval/probe partitions
- target: either the local-policy regime or a goal-conditioned route must be
  reached, not merely underfit

### Hidden-orbit transfer

- 12-symbol permutation, horizon 8
- equal examples for NTP and MTP
- primary comparison: first-block versus final-block x2 probe

## Runs

Run at least:

- MTP seeds 0, 1, 2
- NTP seeds 0, 1, 2
- MTP removal at the first checkpoint with a stable basin

Suggested initial optimizer:

```text
AdamW, lr=3e-4, warmup=1000, batch=256
train until a stable local or route regime is reached
```

If a run remains below 45% exact and below 45% legal-move accuracy after
1,000,000 examples, mark it underfit and do not use it as evidence.

## Required reporting

For every condition report:

- first-step and exact accuracy
- legal-move accuracy
- paired-goal and random-control sensitivity
- block-1 and final-block probes
- activation-patch effect
- number of examples and wall time

The scale experiment is confirmatory only if it reaches a learned regime. An
underfit run is logged as inconclusive.
