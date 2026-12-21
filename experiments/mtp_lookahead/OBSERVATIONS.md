# Observations

This file is append-only. Predictions live in `predictions*.json` and are never
edited after running the associated experiment.

## 2026-11-01: v1 standard Path-Star

- NTP at 600 steps: first-step accuracy 14.0%, exact teacher-forced accuracy
  3.1%, block-1 step2/step3 probes 14.1%/14.7%.
- Marginal MTP at 600 steps: first-step accuracy 20.6%, exact teacher-forced
  accuracy 20.5%, block-1 step2/step3 probes 15.2%/14.9%.
- Marginal MTP block-1 endpoint probe was 100%. The endpoint is visible in the
  query, so this is input access, not lookahead.
- Block-2 step3 was 99.8% for MTP. In the undirected arm topology, step3 is the
  endpoint's local neighbor and is reverse-reachable without knowing the route.
- Training marginal MTP to 3000 steps reached only 26.1% first-step accuracy.

Verdict: the v1 layer-1 lookahead prediction failed. The topology admits a
reverse/local shortcut.

## 2026-11-01: v2 decoy topology

- Six decoy incoming edges were added to the endpoint so the endpoint no longer
  uniquely identifies its predecessor by local reverse traversal.
- At 600 steps, first-step accuracy was:
  - NTP seeds 0/1/2: 16.1%, 17.3%, 17.0%.
  - Marginal MTP seeds 0/1/2: 48.7%, 50.8%, 21.7%.
- Marginal MTP seed 2 reached only 28.9% after 1200 steps.
- The improvement occurred as a sudden seed-dependent transition, not a smooth
  representational trend.

Verdict: MTP helps, but the transition time is seed-sensitive.

## 2026-11-01: v4 counterfactual endpoint swap

- For marginal MTP seed 0 at 600 steps, valid local moves were 98.8% of
  predictions.
- Both endpoints in a swapped pair were correct only 6.3% of the time.
- Changing the endpoint changed the first prediction 58.5% of the time, but the
  alternative endpoint was predicted correctly only 27.1% of the time.
- NTP seed 0 changed predictions 7.4% of the time and paired-goal accuracy was
  0.02%.

Verdict: endpoint perturbation alone is not evidence of correct goal use.

## 2026-11-01: v5 MTP removal

- MTP and MTP-removal runs were identical through step 500.
- At step 500: first-step accuracy 47.1%, block-2 step1 probe 48.4%.
- At step 1000 after removal: first-step accuracy 50.8%, refitted block-2 step1
  probe 49.2%, frozen block-2 step1 probe 48.0%.
- Block-1 step1 probes stayed at 12.6-13.7%.
- Paired-goal accuracy stayed at 8.4%.

Verdict: the local-step information has strong representational inertia. The
state is not a goal-conditional plan.

## 2026-11-01: v6 random-endpoint negative control

- The valid alternative endpoint and an endpoint absent from the graph were
  swapped into the same prompt separately.
- Continued marginal MTP at step 1000:
  - legal local move: 99.95%;
  - paired-goal accuracy: 10.8%;
  - valid-endpoint sensitivity: 35.4%;
  - random-endpoint sensitivity: 35.4%;
  - valid minus random sensitivity: 0.05 percentage points.
- NTP at step 1000:
  - legal local move: 36.9%;
  - paired-goal accuracy: 0.5%;
  - valid-endpoint sensitivity: 20.8%;
  - random-endpoint sensitivity: 24.0%.
- MTP removed at step 500:
  - at removal: valid/random sensitivity 60%/61%, paired goal 5%;
  - at step 1000: valid/random sensitivity 18%/17%, paired goal 8%;
  - frozen block-2 step1 probe stayed at 49.8%.

Verdict: endpoint sensitivity is generic prompt fragility, not
goal-conditioned route planning. Removing MTP reduces that fragility while the
local-step representation remains intact.

## 2026-11-01: simplified ranking MTP

- A single-head Plackett-Luce ranking loss at 1200 steps reached 16.9%
  first-step accuracy.
- Valid-endpoint sensitivity was 0.4%.

This is a simplified ranking objective, not a reproduction of the dynamic RITF
method in Frydenlund et al. (2026). Its failure is not evidence against that
method.

## 2026-11-02: final disjoint-pool experiments

- Train, behavior-evaluation, probe-fit, and probe-test episodes are now
  disjoint slices of one unique graph/permutation pool.
- Path-Star two-layer, five seeds, 2000 steps:
  - NTP exact 49.6 +/- 0.9%, token 87.4 +/- 0.2%, legal move 99.9 +/- 0.1%,
    paired goal 0.05 +/- 0.03%.
  - MTP exact 37.6 +/- 21.0%, legal move 81.6 +/- 29.6%, paired goal
    5.9 +/- 6.7%.
  - MTP reached the local-action regime in 3/5 seeds.
  - Conditional on convergence, MTP exact was 48.1 +/- 1.8% and token accuracy
    87.0 +/- 0.4%.
- Arm sweep for converged MTP:
  - A=2 exact 48.1% vs local-policy theory 50%.
  - A=3 exact 34.6% vs 33.3%.
  - A=4 exact 25.8% vs 25.0%.
- Orbit, three seeds, 2000 steps:
  - Both NTP and MTP had 100% autoregressive exact accuracy.
  - Block-1 x2 probes were 8.5% (NTP) and 9.7% (MTP), near 8.3% chance.
  - Final-block x2 probes were 10.5% (NTP) and 98.5% (MTP).
  - MTP's answer-start x2 head reached 98.9%.
- Causal interventions:
  - Path-Star valid-vs-random prefix patch difference was 0.6 points.
  - Orbit valid-vs-random prefix patch difference was 100 points.
  - Orbit token-restricted block-1 patch difference was 43.5 points.
  - Orbit probe-subspace projection was no more damaging than random
    projection.
- Depth and scale:
  - Two and three layers stayed local.
  - One four-layer seed routed (paired goal 61.6%); two other seeds stayed
    local (14.6%, 10.7%).
  - A 1.25M-parameter model stayed local (paired goal 7.4%, exact 49.2%).
- Removal after convergence:
  - Two-layer local state: frozen final-layer probe retained 98.2% over 500
    NTP steps; paired goal remained 7.8%.
  - Four-layer route state: paired goal was 56.3% before removal and 59.9%
    after; frozen final-layer probe remained 91.7%.

Verdict: the final evidence supports output-local predictive state and
task-dependent use, not a universal claim that MTP creates early planning.

## 2026-11-02: 124M-scale attempt

- A 17-layer, width-768 MTP model had 120.8M parameters and ran on the local
  8GB RTX 4060 without OOM.
- After 1200 steps at batch size 32 (38.4K examples), first-step accuracy was
  14.1%, exact accuracy 0.2%, paired-goal accuracy 0.6%, and block-1 arm probe
  52.0%.
- The run did not learn the task. It is therefore an inconclusive scale attempt,
  not evidence against goal routing at 124M.
- No checkpoint was saved for this exploratory attempt.

Verdict: a 124M-scale claim remains unverified. Equal-loss or converged
checkpoints and a much larger token budget are required.

### 124M easy-task attempt

- A two-hop Path-Star variant still used a 120.8M, 17-layer model.
- After 600 steps and 19.2K examples, first-step accuracy was 34.2%, legal-move
  accuracy 68.8%, and paired-goal accuracy 4.7%.
- The first-step probe rose gradually from 11.3% in block 1 to 27.3% in block
  17, while block-1 arm choice stayed at 50.8%.
- The model learned the visible endpoint head and some local transitions but did
  not converge to either a clean local policy or a clean route.

Verdict: this remains an underfit scale run. It strongly reinforces that the
token budget, not parameter count alone, must be matched for any scale claim.

## 2026-11-02: corrected RITF architecture

- The initial ranking baseline incorrectly reused the final semantic head.
- The corrected implementation follows Appendix H of Frydenlund et al.:
  second-to-last-layer hidden state, separate ranking projection, and
  Plackett-Luce renormalization after each ranked token.
- After 2000 steps at four layers:
  - exact accuracy: 49.2%;
  - legal local move: 99.95%;
  - paired-goal accuracy: 0.34%;
  - block-1 arm probe: 50.2%;
  - block-4 first-step probe: 50.8%.

Verdict: corrected RITF-style supervision still reaches the goal-agnostic
local-action basin on this decoy topology. This does not claim a full
reproduction of the external RITF data/tokenization pipeline.

## 2026-11-02: multi-seed head ablation

- Three converged two-layer local-action checkpoints were ablated one attention
  head at a time.
- No ablation increased paired-goal accuracy by more than one percentage point
  over that checkpoint's own base.
- The four-layer route checkpoint retained above 90% first-step accuracy after
  most single-head ablations; block-1 head 2 was the main exception (17.8%).

Verdict: the local-action policy has no hidden goal head to reveal, while the
formed route is distributed and partly redundant.

## 2026-11-02: 1.25M orbit scale check

- Two seeds used four layers, width 192, FFN 384, and 1.26M parameters.
- Both reached 100% exact autoregressive accuracy.
- Block-1 x2 probes were 8.1% and 8.0%.
- Final-block x2 probes were 100% and 99.9%.

Verdict: the output-local future state replicates at the upper end of the
requested tiny-model parameter range.

## 2026-11-02: converged 113.8M orbit scale test

- NTP and MTP each used 9 layers, width 1024, about 113.8M parameters, and two
  seeds.
- Best held-out checkpoints reached 99.5 +/- 0.7% (NTP) and 99.8 +/- 0.3% (MTP)
  autoregressive exact accuracy.
- Block-1 x2 probes were 8.4 +/- 0.3% for NTP and 8.9 +/- 0.1% for MTP.
- Final-block x2 probes were 12.1 +/- 1.4% for NTP and 90.8 +/- 9.9% for MTP.

Verdict: the output-local MTP future state survives a roughly 370x parameter
increase over the 308K model. This resolves the 100M+ scale gate for the
output-local claim, but not for Path-Star goal routing.

## 2026-11-02: uncontended 113M attempt

- A 113.8M, nine-layer, width-1024 MTP model used a clean GPU and 76.8K samples.
- First-step accuracy was 26.0%, exact accuracy 26.0%, and paired-goal accuracy
  0.4%.
- Block-1 first-step probe was 13.5%; the visible endpoint probe rose to 100%
  in deeper blocks.

Verdict: still underfit for a scale claim, but the visible-future shortcut again
dominated deeper representations. This run is excluded from the main mechanism
claim.

### Final long scale attempt

- A warmup-enabled 113.8M run was started for 3000 steps and 192K examples.
- The shared GPU was again occupied by an independent training process after
  the first evaluation, reducing throughput by more than an order of magnitude.
- The run was stopped before producing a converged checkpoint and is not counted
  as evidence.

### Paired-goal Path-Star P124

- The frozen P124 protocol targeted a two-hop Path-Star task with a nine-layer,
  width-1024 model at 113.8M parameters, batch size 32, and 300 steps.
- The run was terminated before producing a result JSON or checkpoint.
- It is recorded as an incomplete resource-bound attempt and is excluded from
  every mechanism and scale claim.

