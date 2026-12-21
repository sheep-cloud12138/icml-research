# Literature claim audit

This file records the exact sources used for the paper's literature claims. It is
not a substitute for the papers themselves; it records where each sentence-level
claim was checked.

| Key | Source and status | Claim used in the paper | Checked evidence |
|---|---|---|---|
| `dutta2025assessing` | Dutta, Ansari, Das, IJCNLP-AACL 2025, DOI `10.18653/v1/2025.ijcnlp-long.50`; formal proceedings | ICL performance on partially ordered relations saturates as prompt complexity increases | `research/lit/dutta2025.txt`, abstract and Sections 4--5: the paper introduces inductively increasing complexity and reports saturated performance despite more demonstrations |
| `ansari2026identifiability` | Ansari, Dutta, Das, arXiv:2608.14004v1, 14 Aug 2026; preprint | Exact open-world TRUE/FALSE/UNKNOWN completion trichotomy and order-dimension characterization | `research/lit/text/2608.14004_full.txt`, abstract: "exact completion trichotomy" and "dimension at most s is necessary and sufficient" |
| `zhou2026geometry` | Zhou, arXiv:2610.00910v1, 1 Oct 2026; preprint | Language models address facts by order of mention, not only by names | `research/lit/text/geometry_contextual_relations_clean.txt`, abstract: "represent the fact ... by its order of mention, not by the name" |
| `fang2025rethinking` | Fang et al., ICLR 2025; formal conference paper | ICL is sensitive to context ordering and invariance is a nontrivial design problem | `research/lit/text/rethinking_invariance_icl_clean.txt`, abstract: "sensitivity to the ordering of context examples"; paper introduces InvICL |
| `chen2023positional` | Chen et al., arXiv:2311.18194, 2023; preprint | Positional encodings can break ICL invariance | `research/lit/text/positional_info_invariant_icl_clean.txt`, abstract: "positional encodings in LLMs would break ICL invariance" |
| `lawrence2026augment` | Lawrence et al., ICLR 2026; formal conference paper | Canonicalization/symmetry breaking can remove label-relevant information | `research/lit/text/lawrence_augment_clean.txt`, abstract and introduction: canonicalization can discard useful information when the symmetry is not label-invariant |

## Use in the manuscript

The paper uses Ansari et al. only as a label-oracle justification, not as a new
theorem. It uses Zhou et al. as related evidence for order-of-mention addressing,
not as a claim that every model uses the same address. The Dutta et al. claim is
about saturation with increasing prompt complexity, not a universal monotonic
degradation claim. The two 2026 preprints are cited as preprints, not as formally
published papers.
