# A-Conference Submission Gates

Frozen: 2026-11-02

This file defines the evidence required before calling the draft submission
ready. Passing a gate requires stored results, not an intention to run.

Current advisory status: **submission-ready with a narrow scope**. The final
five-paper comparison ranks the target first and recommends Minor Revision. This
is not a guarantee of conference acceptance.

| Gate | Requirement | Status |
|---|---|---|
| Baseline fidelity | RITF-style baseline uses second-last-layer representation, independent projection, and Plackett-Luce loss | **Passed in reduced setup** |
| Behavioral identification | Valid goal, alternative goal, and random-token controls on disjoint data | **Passed** |
| Multi-seed behavior | At least 5 Path-Star seeds and 3 orbit seeds | **Passed** |
| Multi-seed causality | Activation interventions on at least 3 converged seeds | **Passed** |
| Depth robustness | 2, 3, and 4 layers with explicit failure seeds | **Passed** |
| Parameter robustness | 88K, 308K, 440K, 573K, and 1.25M models | **Passed** |
| Route removal | Remove MTP after route formation and continue NTP | **Passed** |
| Scale validation | A converged 100M+ or natural-language replication | **Passed for the output-local orbit claim; Path-Star 100M+ remains open** |
| Independent review | Comparative review against four formal ICML papers | **Advisory round completed; strict isolation unavailable** |
| Final paper audit | Every claim linked to evidence; no underfit run used as mechanism evidence | **Passed** |

## Current blocking issue

The 8GB local GPU can instantiate a 120.8M model. The converged two-seed 113.8M
orbit comparison provides the required scale evidence for the output-local
claim: NTP and MTP reach 99.5±0.7% and 99.8±0.3% exact accuracy, while
final-block x2 probes are 12.1±1.4% and 90.8±9.9%. Several Path-Star 100M+
attempts remained underfit; a longer 192K-example attempt was stopped when an
independent workload again occupied the GPU. Path-Star scale therefore remains
open:

- a converged 100M+ synthetic run with a matched example budget; or
- a 124M FineWeb-Edu run with equal-loss checkpoints.

## Definition of done

The paper can be declared A-conference ready only when:

1. all table/figure claims map to a stored result file;
2. every claimed scale result is converged and reported at its stated scope;
3. an independent reviewer cannot explain the main effect by the random-token
   control alone;
4. limitations include every failed prediction and underfit run;
5. the final PDF is rebuilt from the archived source and figures.
