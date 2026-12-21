# MTP Lookahead State: Pilot Preregistration

Date frozen: 2026-11-01 (Asia/Hong_Kong)

## Research question

Does multi-token prediction (MTP) create a *portable, linearly readable
lookahead state* in the first Transformer block, rather than only improving the
final next-token classifier?

We study the in-context Path-Star task. A graph has one center, two arms, and
four nodes per arm. The model sees a shuffled edge list and a query
`(center, endpoint)`. It must output the three unknown intermediate nodes and
the known endpoint.

NTP receives one next-token loss at each answer position. MTP adds three
independent auxiliary heads at the same positions, predicting future steps
2, 3, and 4. The backbone and first-token head are identical across arms.

## Why this is not a rerun of Frydenlund et al. (2026)

Their recent paper attributes Path-Star learning to denser and mixed-hop
supervision, but explicitly does not probe hidden states. The joint
multi-token prediction paper (Ahn et al., 2025) argues for a representation
bottleneck but does not report layerwise linear probes. We test whether that
mechanistic claim is true at the first block and whether the state survives
removal of the auxiliary loss.

## Primary predictions

### H1: shallow lookahead emerges with MTP

At equal optimizer steps and data, use ridge probes on held-out graphs. Read
the residual stream at the answer-start token from block 1 and decode:

- `step2`: the second unknown path node;
- `step3`: the third unknown path node;
- `endpoint`: the endpoint already present in the query, used as a
  representation/access control rather than evidence of planning.

Quantitative prediction: after 600 steps, block-1 MTP probes for `step2` and
`step3` will each exceed 45% node accuracy (roughly 7x chance over 32 node
tokens). They will exceed the NTP probes by at least 20 percentage points.

MTP will also reach at least 80% teacher-forced first-step accuracy while NTP
will remain below 65%.

### H2: the lookahead state has inertia

First train MTP for 300 steps, then disable every auxiliary loss and continue
NTP for another 300 steps. Reuse the probe fitted immediately before removal
and also refit probes at the end.

Quantitative prediction: the frozen step2/step3 probe will retain at least 75%
of its pre-removal accuracy, and refitted probes will not fall by more than 10
percentage points. First-step accuracy will not fall by more than 10 points.

This tests retention under the same task. Retention alone does not prove that
the state is favored by NTP; a later shortcut-transfer experiment is required
to test active erasure.

## Adversarial predictions

These are deliberately different from H1/H2 and are the outcomes most likely
to falsify the proposed mechanism.

1. Auxiliary heads improve only the final-layer classifier. Block-1 step2 and
   step3 probes remain within 10 points of NTP, while final-layer decoding and
   output accuracy rise. Interpretation: MTP changes optimization or routing,
   not where the plan is stored.
2. Both models already encode the future nodes in block 1. Interpretation:
   Path-Star learnability is not explained by the emergence of a shallow
   lookahead state; the causal bottleneck lies elsewhere.
3. The probe gap disappears when NTP is evaluated at matched first-step
   accuracy. Interpretation: the apparent state difference is an optimization
   speed difference, not an objective-induced representational difference.
4. Removing MTP rapidly destroys refitted probe accuracy but leaves the frozen
   probe usable. Interpretation: information remains in a rotated/changed
   representation, but the original coordinates are not stable.

## Controls

- Model train, probe-train, and probe-test graphs are disjoint.
- All nodes are sampled without replacement from a 32-token node vocabulary.
- Edges are shuffled per example; arm order is not encoded in the source.
- NTP and MTP use the same backbone seed, graph data, batch order, and
  optimizer-step budget.
- The endpoint is explicitly marked as an input-control label.
- Probe readout is linear only. A node-token chance baseline is 3.125%.
- Probe results are compared by node-label accuracy, not output-path accuracy.
- Each run records wall time and parameter count.

## Stop rules

- Stop the pilot if neither arm reaches 60% teacher-forced first-step accuracy;
  increase training steps or simplify to three nodes per arm before interpreting
  probes.
- Stop if probe-test accuracy is near chance for every layer and horizon.
- Do not claim feature inertia if the continued NTP loss still requires the
  same planning computation. In that case, only claim state retention.
- Do not treat endpoint decodability as lookahead evidence because the endpoint
  is present in the query.

## Predeclared probe protocol

- Block-1 or block-2 residual state at the answer-start token.
- Train and test split: separate generated graph sets.
- Ridge alpha: 1.0, fixed before fitting.
- Features standardized using probe-train statistics only.
- Node vocabulary: 32 IDs; expected chance accuracy 3.125%.
- Three seeds for the final pilot; the first run is a smoke test and may only
  change non-scientific engineering settings.

