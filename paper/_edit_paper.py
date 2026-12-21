from pathlib import Path

edits = {}

edits['sections/04_results.tex'] = [
("The five-seed $2\\times2$ factorial in Figure~\\ref{fig:factorial}(a) reverses the\noriginal hypothesis.",
 "The five-seed $2\\times2$ factorial in Appendix Figure~\\ref{fig:factorial}(a)\nreverses the original hypothesis."),
("The transfer matrix in Figure~\\ref{fig:factorial}(b) explains the cost.",
 "The transfer matrix in Appendix Figure~\\ref{fig:factorial}(b) explains the cost."),
]

edits['sections/05_analysis.tex'] = [
("""\\paragraph{What the failed predictions teach.}
The ledger contains $46$ predictions, of which $35$ pass and $11$ fail. The most
informative failures are E31-P1--P3, which expected symbol canonicalization to
dominate; the data reverse that expectation. E36-P1/P4 fail because test-time
canonicalization does not rescue random/random training and eight-variant averaging
is smaller than expected. E33-P3 fails because the random five-element model is
biased but not constant; E38-P2 because Latin-square accuracy is $0.567$; E40-P2
because the Pythia gain is $0.018$. These failures constrain the claim: the
contribution is the stage-dependent pattern, not a generic accuracy boost.
""",
 """\\paragraph{What the failed predictions teach.}
The ledger contains $46$ predictions ($35$ pass, $11$ fail). E31-P1--P3 expected
symbol canonicalization to dominate, but the data reverse that expectation.
E36-P1/P4, E33-P3, E38-P2, and E40-P2 fail because test-time canonicalization does
not rescue random training, averaging helps less than expected, the random model is
biased rather than constant, Latin-square accuracy is $0.567$, and the Pythia gain
is $0.018$. These failures constrain the claim to a stage-dependent pattern, not a
generic accuracy boost.
"""),
("""\\paragraph{Scope and limitations.}
The evidence is limited in six ways. First, the tasks are synthetic and small:
four-, five-, and six-element posets and $3\\times3$ Latin squares. Second, the main
model is a six-layer encoder; the pretrained replications cover Pythia-70M and
Qwen2.5-0.5B-Instruct on fold $0$, not a five-fold sweep. Third, the canonicalized
test is an oracle interface: canonicalization is cheap here but may be expensive
in a large relational database. Fourth, the position ablation shows necessity, not
a complete mechanism inside the network. Fifth, the five-element all-fold analysis
is post-hoc and reuses one OOD bank: folds change the training split, not the
evaluation examples, so it measures optimization stability rather than
independent-data replication. The six-element bank is independent of the
five-element bank, but its conditions still share one test set; it strengthens
structural generalization, not population-level inference about new tasks. Sixth,
the accuracy magnitudes depend on model prior: Pythia and Qwen are less name-bound
than the tiny encoder, so the recipe is a boundary result rather than a universal
accuracy improvement. These limitations rule out universality or
state-of-the-art claims, but are compatible with the stage-decomposition claim.
""",
 """\\paragraph{Scope and limitations.}
Six limitations bound the evidence: the tasks are synthetic four- to six-element
posets and $3\\times3$ Latin squares; the main model is a six-layer encoder, while
Pythia-70M and Qwen2.5-0.5B cover only fold $0$; the canonicalizer is an oracle
interface that may be costly at scale; the position ablation shows necessity, not
a complete circuit; the five-element all-fold analysis is post-hoc and shares one
OOD bank, and the six-element bank also shares one test set, so these intervals
measure optimization stability rather than new-task sampling; and accuracy depends
on model prior, with pretrained models already less name-bound. These limits rule
out universality or state-of-the-art claims, but not the stage decomposition.
"""),
]

edits['sections/06_related.tex'] = [
("""\\paragraph{Relational in-context reasoning.}
Most theoretical work on ICL studies function classes or algorithmic tasks
\\citep{garg2022what,akyurek2023what,olsson2022incontext}. Relational prompts add
transitivity, antisymmetry, and genuine incomparability, so a finite prompt may
not identify a unique completion. \\citet{dutta2025assessing} evaluate ICL on
partial orders and report saturation as prompt complexity grows;
\\citet{ansari2026identifiability} give an exact open-world trichotomy and an
order-dimension account of what a finite prompt identifies. We use their
trichotomy as a label oracle and ask which surface variables a trained model uses,
and at which stage an invariance intervention is effective. We do not claim a new
identifiability theorem.
""",
 """\\paragraph{Relational in-context reasoning.}
Most ICL theory studies function classes or algorithmic tasks
\\citep{garg2022what,akyurek2023what,olsson2022incontext}. Relational prompts add
transitivity, antisymmetry, and genuine incomparability, so a finite prompt may
not identify a unique completion. \\citet{dutta2025assessing} report saturation as
prompt complexity grows; \\citet{ansari2026identifiability} give an exact
open-world trichotomy and an order-dimension account. We use their trichotomy as a
label oracle, not as a new theorem, and ask which surface variables a trained model
uses and when an invariance intervention works.
"""),
("""\\paragraph{Invariance and order sensitivity.}
\\citet{fang2025rethinking} identify ordering sensitivity in ICL and propose an
invariant ICL method; \\citet{chen2023positional} show that positional information
matters for invariant ICL in simple function classes. These papers treat
permutation invariance mainly as a property of the ICL algorithm or architecture.
Our setting has two label-preserving groups acting on the same prompt, and we
factor them experimentally. \\citet{zhou2026geometry} provides a complementary
mechanism: language models address facts by order of mention, not by the names in
the question. That helps explain why fact order is a strong training cue, but it
does not test canonicalization or name transfer.
""",
 """\\paragraph{Invariance and order sensitivity.}
\\citet{fang2025rethinking} identify ordering sensitivity in ICL and propose an
invariant method; \\citet{chen2023positional} show that positional information
matters in simple function classes. These papers treat permutation invariance as a
property of the algorithm or architecture. We instead factor two label-preserving
groups acting on the same prompt. \\citet{zhou2026geometry} shows that language
models address facts by order of mention, which helps explain the training cue but
does not test canonicalization or name transfer.
"""),
("""\\paragraph{Lexical symmetry and symbol binding.}
\\citet{akyurek2023lexsym} formalize compositionality as lexical symmetry and use
renaming-based augmentation. Our results are consistent with the value of that
augmentation, but add a boundary: random renaming does not by itself produce
invariance to unseen names, and a canonical interface recovers performance only
when the training representation exposes the relational structure. Work on
variable binding shows that Transformers can implement addressable binding through
residual-stream memory and attention routing \\citep{wu2025variable}; task-schema
work argues that task recognition and input-output binding are separable
\\citep{kim2025taskschema}. These accounts are compatible with our behavioral
asymmetry, but we do not identify the underlying circuit.
""",
 """\\paragraph{Lexical symmetry and symbol binding.}
\\citet{akyurek2023lexsym} formalize compositionality as lexical symmetry and use
renaming augmentation. We add a boundary: random renaming does not by itself
produce unseen-name invariance, and a canonical interface recovers performance only
when training exposes the relational structure. Variable-binding and task-schema
work \\citep{wu2025variable,kim2025taskschema} offers compatible mechanisms, but we
do not identify the underlying circuit.
"""),
("""\\paragraph{Shortcut learning and distribution shift.}
The failure we study is a shortcut in the sense of \\citet{geirhos2020shortcut}: a
feature is predictive in training but not part of the target relation. The
group-held-out protocol makes that feature useless at test time. Unlike standard
IID evaluation, it separates \\emph{raw} name transfer from a \\emph{canonicalized}
interface. An oracle canonicalizer can make a model appear name-invariant while the
model itself still requires the canonical vocabulary; we report both numbers and
treat the difference as part of the result.
""",
 """\\paragraph{Shortcut learning and distribution shift.}
The failure is a shortcut in the sense of \\citet{geirhos2020shortcut}: a feature is
predictive in training but not part of the target relation, and the group-held-out
split makes it useless at test time. An oracle canonicalizer can make a model
appear name-invariant while it still requires canonical tokens, so we report raw
and canonicalized interfaces separately.
"""),
]

edits['sections/07_conclusion.tex'] = [
("""A relational prompt has more than one label-preserving symmetry, and those
symmetries need not be repaired at the same stage. In a controlled open-world
poset task, fact-order canonicalization during training is the dominant
intervention, while symbol canonicalization is useful mainly as an inference-time
interface. Randomly permuting symbols and facts is not a certificate of
invariance: a model trained on both nuisances still changes predictions under
label-preserving re-renderings, and its raw unseen-name accuracy remains near
chance. A canonicalized test can recover performance, but only when the training
representation already exposes the relational structure. The asymmetric recipe is
strongest on five- and six-element structural OOD; the position ablation shows
that its training effect depends on positional binding, while pretrained models
are substantially less name-bound. The actionable lesson is to report the
distribution-shift matrix rather than a single ``unseen'' number: native seen, raw
shifted, and canonicalized interface measure different capabilities. Future work
should test learned canonicalizers, larger pretrained models, and natural-language
relational prompts. Until then, the safe conclusion is narrow: identify which
nuisance is part of the representation and which is part of the interface,
intervene at the right stage, and do not confuse augmentation with invariance.
""",
 """A relational prompt has multiple label-preserving symmetries, and they need not
be repaired at the same stage. In controlled open-world posets, fact-order
canonicalization during training is the dominant intervention, while symbol
canonicalization is useful mainly as an inference-time interface. Randomizing both
is not a certificate of invariance: predictions still change under label-preserving
re-renderings, and raw unseen-name accuracy stays near chance. A canonicalized test
recovers performance only when training exposes the relational structure. The
asymmetric recipe is strongest on five- and six-element structural OOD; its effect
depends on positional binding, while pretrained models are already less name-bound.
Report native, raw-shifted, and canonicalized accuracy separately; do not confuse
augmentation with invariance.
"""),
]

for name, pairs in edits.items():
    path = Path(name)
    text = path.read_text(encoding='utf-8')
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f'pattern not found in {name}: {old[:100]!r}')
        text = text.replace(old, new, 1)
    path.write_text(text, encoding='utf-8', newline='\n')
print('edits applied')
