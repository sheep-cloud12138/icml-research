# E78: causal readout steering on the tiny Transformer

Date frozen: 2026-11-02

## Question

The paper shows that linear probes recover the UNKNOWN-versus-FALSE distinction
weakly in the RR model and strongly in the CR model. A reviewer can still ask
whether the weak RR signal is merely unused by the output head (a threshold
account) rather than unavailable to the tested readout. E78 adds a causal test:
fit a UNKNOWN-versus-FALSE direction on the RR training representation, add that
direction to the final pooled state, and select its strength on validation data.

This is a diagnostic test of the tested final-state readout, not a claim about
all possible internal codes.

## Fixed design

- Checkpoints: the saved E49 `RR_fixed` and `CR_online` seed-4 checkpoints for
  folds 0--4. No retraining and no checkpoint selection on test.
- Data: the same clean prompt-orbit pools and fold definitions as E57/E61.
- Direction: binary logistic regression on RR train states, UNKNOWN versus
  FALSE only, with the regularization strength selected on the validation fold.
- Intervention: add `alpha * direction` to the final normalized pooled state
  before the classifier. `alpha` is selected only on the validation fold.
- Test: the held-out orbit fold, with four nuisance draws averaged exactly as in
  E49/E61.
- Controls: a fixed Gaussian random direction and a component-permuted version
  of the fitted direction, with the same validation-only alpha selection.

## Predictions

- **E78-P1:** RR steering increases UNKNOWN recall by at least `0.10` over the
  unsteered RR model while changing FALSE recall by no more than `0.05` in the
  downward direction, averaged over the five folds.
- **E78-P2:** RR steering exceeds both the random-direction and
  permuted-direction controls by at least `0.05` balanced accuracy.
- **E78-P3:** If P1 fails, the result is retained as a negative causal test: a
  linearly decodable direction is not sufficient to repair the tested readout.

## Stop rule

Run all five folds once. Do not tune the direction, alpha grid, checkpoint, or
test representation after seeing test results. If no validation alpha satisfies
the FALSE-recall guard, use alpha zero and report the failure rather than
searching test thresholds.
