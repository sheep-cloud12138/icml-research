# Reviewer-facing claim audit

## Claims supported by multi-seed evidence

| Claim | Evidence | Scope |
|---|---|---|
| NTP can learn a goal-agnostic legal-action policy | 5/5 seeds; exact 49.6±0.9%, legal move 99.9±0.1%, paired goal 0.05±0.03% | 2-layer, 308K, Path-Star |
| The local-policy law predicts arm-count behavior | A=3/4 exact: 33.6±0.8%/25.7±0.1%; theory 33.3/25% | 3 seeds each |
| MTP improves orbit future-state decodability in the final block | 3 seeds; final x2 98.5±2.2% vs 10.5±1.1% | 2-layer, orbit |
| MTP does not create a first-block orbit plan | 3 seeds; block-1 x2 9.7±0.5% vs 8.5±0.3% NTP; chance 8.3% | 2-layer, orbit |
| Goal-agnostic and route states can both persist after MTP removal | 2-layer local state: frozen 98.2% retained; 4-layer route: paired goal 56.3%→59.9% | two selected converged checkpoints |
| Route use is distributed across heads | 3 local seeds; most four-layer route heads are redundant, one critical head remains | causal head ablation |
| Output-local future state survives 100M+ scale | NTP/MTP exact 99.5±0.7% vs 99.8±0.3%; final x2 12.1±1.4% vs 90.8±9.9%; L1 about 9% | 113.8M orbit, 2 seeds |

## Claims supported by causal intervention

| Claim | Evidence |
|---|---|
| Path-Star endpoint information is not causally mapped to a route | 3-seed full-prefix valid-vs-random patch difference -2.5±1.9 pp; patched route is near coin flip |
| Orbit rule information is causally used | 3-seed valid-vs-random prefix difference 98.9±1.4 pp; token-restricted block-1 difference 46.5±11.7 pp |
| Linear probe coordinates are not necessarily the causal output basis | rank-8 probe-subspace projection is no worse than random subspace |

## Claims intentionally not made

- MTP is generally harmful or never learns planning.
- The existence of invalid MTP latent shortcuts is new; Zhong et al. (2026)
  already report structural hallucinations and propose trajectory grounding.
  This paper contributes the goal-counterfactual and activation-based
  identification protocol.
- The results contradict Frydenlund et al.; their dynamic RITF objective is not
  reproduced here.
- The results establish behavior of industrial MTP at 7B+ scale.
- Linear probe success alone demonstrates planning.
- A four-layer transition is reliable; it occurs in one of three checked seeds.

## Main threats to validity

1. **Synthetic task specificity.** The Path-Star task is deliberately
   adversarial. The counterfactual protocol should be repeated on arithmetic
   and natural-language planning tasks before a broad empirical claim.
2. **Scale.** The output-local orbit claim is validated at 113.8M parameters.
   The Path-Star route claim and natural-language transfer still require a
   converged 100M+ validation.
3. **Causal analyses.** Activation patches and head ablation are now repeated
   on three converged local or orbit seeds; the formed-route positive control
   still has only one seed.
4. **Probe capacity.** Ridge probes are intentionally weak. A negative probe
   result is not proof that no non-linear representation exists.
5. **Ranking baseline.** The corrected implementation uses a
   second-last-layer hidden state, separate projection, and Plackett-Luce
   renormalization, but it is not the full external data/tokenization pipeline.

## Minimum work before submission

- Replace the corrected RITF-style result with the official implementation if
  available; otherwise retain the explicit data/tokenization caveat.
- Repeat activation patches across 3 converged seeds.
- Add one non-Path-Star benchmark with hidden future targets.
- Run the 125M Path-Star or FineWeb-Edu comparison if the paper is to claim
  path-routing scale rather than output-local predictive-state scale.
- The attempted 120.8M synthetic run used only 38.4K examples and did not
  converge; it must not be reported as a scale claim.
- A second 120.8M run on a two-hop task used 19.2K examples and also remained
  underfit.
- A 113.8M run used 76.8K examples but also failed to reach a learned regime.
- A longer 113.8M run was stopped after an independent process again occupied
  the GPU.
- Have an independent reviewer audit whether the random-endpoint control is
  sufficient for the claimed notion of goal use.
