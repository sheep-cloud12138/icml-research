# Revision Response to the Advisory Review

Date: 2026-11-02

## P0: Missing large-scale result

**Status: partially resolved, with remaining scope disclosed.**

Several Path-Star runs did not converge and remain excluded. A separate
113.8M-parameter orbit experiment did converge: NTP and MTP reach 99.5±0.7%
and 99.8±0.3% exact accuracy, while final-block x2 probes are 12.1±1.4% and
90.8±9.9%. This validates the output-local claim at 100M+ scale, but not
Path-Star route learning or natural-language transfer.

The text does not claim that Path-Star route behavior or industrial language
modeling scales. `SUBMISSION_GATES.md` distinguishes the validated orbit scale
result from the still-open Path-Star/natural-language gate.

## P1: RITF fidelity

**Status: materially improved.**

The first ranking implementation incorrectly used the final semantic head. The
corrected implementation now:

- reads the second-to-last-layer hidden state;
- uses a separate ranking projection;
- applies Plackett-Luce renormalization after each ranked token.

The corrected result is 49.2% exact and 0.34% paired-goal accuracy. The paper
still states that the external data/tokenization pipeline is not reproduced.

## P1: Novelty positioning

**Status: resolved in framing, constrained by prior work.**

The paper no longer claims to discover MTP structural shortcuts. It leads with:

1. a paired-goal and random-token identification protocol;
2. a quantitative local-policy law;
3. layerwise plus causal evidence separating decodability from use;
4. the distinction between local-action inertia and route inertia.

Zhong et al. (2026) is discussed as a complementary trajectory-grounding paper.

## P1: Multi-seed causality

**Status: resolved.**

Activation transplantation and head ablation are now repeated on three converged
Path-Star seeds and three orbit seeds. The target adds a positive control on the
four-layer route model.

## P1: Independent review isolation

**Status: disclosed as incomplete.**

The platform did not provide a technically isolated reviewer context. The two
role-specific reviews are advisory and are not described as strict independent
blind review.

## Remaining submission risks

- The paper cannot claim industrial-scale generality.
- The exact external RITF pipeline is unavailable in this workspace.
- A truly independent human or subagent review remains desirable.
- The 124M result needs a substantially larger token budget if this limitation
  is to be removed.

## Decision

The package now meets the advisory quality gate for a narrow-scope A-conference
submission: the output-local claim is validated at 113.8M parameters, while
Path-Star and natural-language scale claims remain explicitly out of scope.
This is a submission-quality judgment, not an acceptance guarantee.
