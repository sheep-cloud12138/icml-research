# Pilot preregistration: compositional generalization as matrix completion

Date: 2026-11-01

## Question

Can a tiny autoregressive transformer complete unseen cells of a matrix whose rows and
columns are two independent factors?  And does the difficulty track the rank/coherence of
the interaction table rather than the number of observed examples alone?

## Task

Each example is a short token sequence `[BOS] row_id col_id [SEP] -> value` where
`value = M[row_id, col_id]`.  The model is a 2-layer decoder-only transformer trained with
cross-entropy on the final value token.  Rows and columns are factor values; observed cells
are the training set; held-out cells test compositional generalization.

We compare three tables:

1. `random`: independently uniform values in `0..K-1` (full-rank / no compositional rule).
2. `additive`: `M[i,j] = (a_i + b_j) mod K` with random per-row and per-column offsets
   (low-rank compositional rule).
3. `structured_additive`: `M[i,j] = (i + j) mod K` (perfectly balanced low-rank rule).

We vary the observed fraction `p`, and also compare random versus balanced coverage at
matched `p`.  All runs use 3 seeds and identical optimization budgets.

## Predictions before running

These predictions are written before executing the pilot and will not be changed after
seeing the results.

### P1: Full-rank tables cannot be completed

For `random`, held-out accuracy should stay near chance (`1/K = 6.25%`) for every
`p <= 0.8`.  Training accuracy should rise with `p`; the train-test gap should widen.
Falsified if random-table held-out accuracy exceeds 15% at any `p <= 0.8`.

### P2: Low-rank tables show a completion transition

For both additive tables, held-out accuracy should increase monotonically with `p` and show
a visible transition between `p = 0.25` and `p = 0.65`.  At `p = 0.8`, additive held-out
accuracy should exceed 45%.  `structured_additive` should be easier than `additive` at the
same `p` because its table has lower coherence.
Falsified if additive accuracy stays below 20% at `p = 0.8`, or if there is no monotone
increase over `p` in the averaged curves.

### P3: Coverage geometry matters beyond raw sample count

At matched `p`, balanced coverage (every row and column observed) should improve additive
held-out accuracy over random coverage by at least 8 percentage points.  The same
intervention should not rescue the `random` table.

### P4: Capacity is not the bottleneck below the completion threshold

Doubling width from 64 to 128 should change additive accuracy by less than 10 percentage
points at `p = 0.25`, where the table is still data-limited.  At `p = 0.8`, the larger model
may help, but should not erase the full-rank/compositional gap.

## Decision rule

Proceed with the idea only if P2 holds and either P1 or P3 holds.  If P2 fails, this
matrix-completion framing is not supported by the pilot and the project should pivot before
writing a paper.

## Pilot budget

Grid: 3 tables x 6 observed fractions x 3 seeds, plus a balanced-coverage and a width
ablation.  Each run is capped at 800 optimization steps on a 2-layer, width-64 transformer.
Target total wall time: under 3 minutes on the local RTX 4060.
