# Predictive State Is Not a Plan: A Counterfactual and Causal Audit of Multi-Token Prediction

## Abstract

Multi-token prediction (MTP) is often described as teaching a language model to
plan ahead: auxiliary losses predict future tokens, and the auxiliary heads can
be discarded at inference. Yet an improvement in path accuracy does not show
that the model represents the goal of the path. We introduce a counterfactual
audit that changes only the queried goal, a random-token negative control, and
layerwise activation interventions. On a controlled Path-Star task, a
goal-agnostic policy that chooses any legal first edge reaches 87.4% token
accuracy and 49.6% exact-path accuracy with a two-layer model. It attains
99.9% legal-move accuracy while paired-goal accuracy is 0.05%. The observed
exact accuracy follows the predicted `1/A` law as the number of arms A varies
from 2 to 4. First-block probes stay near chance; the relevant action state
appears only in the final block. We then use a permutation-orbit task in which
future states are absent from the source. Here MTP raises last-layer second-step
decodability from 10.5% to 98.5% across three seeds, while first-layer
decodability remains at chance for both objectives. Rule-directed activation
patching changes the MTP prediction by 100 percentage points, versus 0 for an
irrelevant rule edit. When a four-layer model does escape the local-action
basin, removing MTP leaves the route intact, with paired-goal accuracy changing
from 56.3% to 59.9%. Our results separate predictive information, linear
decodability, and causal use. MTP can create a future-predictive state without
creating an early, goal-conditioned plan; aggregate token accuracy cannot
distinguish these cases. The output-local effect survives at 113.8M parameters:
NTP and MTP are both near 100% exact, while their final-block x2 probes are
12.1% and 90.8%. These results turn an evaluation ambiguity into a design
criterion: future-token supervision can improve prediction without installing
goal routing, so goal-conditioned planning must be tested and trained as a
goal-dependent causal pathway rather than inferred from token accuracy.

## 1. Introduction

Next-token prediction (NTP) is a one-step objective, while many reasoning and
planning behaviors require choices that pay off several steps later. MTP adds
supervision on multiple future tokens. The objective has improved pretraining
loss, reasoning benchmarks, and speculative decoding [Gloeckle et al., 2024;
DeepSeek-AI, 2024; Cai et al., 2024]. A common mechanistic interpretation is
that future-token losses force a short-horizon belief state into the backbone.

This interpretation is difficult to test from behavior alone. A model can score
many future tokens correctly by taking a legal local action and then following a
deterministic transition. It can also encode a future token because that token
is visible in the prompt. Neither behavior establishes that the model chooses
the action required by a goal. Path-level accuracy therefore confounds at least
four quantities:

1. whether a token is predictable;
2. whether its identity is linearly decodable;
3. whether a state is causally used by the output circuit;
4. whether the state depends on the requested goal.

Recent work has begun to study the first three. Ustaomeroglu et al. [2026]
compare NTP and MTP with compressed mutual-information estimates and warn that
probe scores are sensitive to target complexity. Frydenlund et al. [2026] show
that MTP and tokenization improve Path-Star learning. Ahn et al. [2025] argue
that a joint prediction bottleneck should enrich the hidden state. These
results motivate a sharper question:

> When MTP improves a planning task, is the model using a goal-conditioned
> route, a goal-agnostic local action, or merely a visible future token?

We answer with a controlled audit rather than another benchmark. The central
device is a goal swap: two prompts display the same graph and source node but
query different endpoints. A goal-agnostic policy cannot solve both. We
subtract a second control in which the endpoint is replaced by a node absent
from the graph. This separates goal-specific behavior from generic prompt
fragility. We complement the behavioral test with layerwise probes, hidden-state
transplantation, rule-targeted activation patching, and removal of the
auxiliary objective after training.

Our main findings are:

- **A local-action trap exists.** On Path-Star, NTP and MTP can reach the
  token-accuracy ceiling of a policy that chooses any legal edge and ignores
  the goal. The converged two-arm MTP runs reach 48.1% exact accuracy versus a
  50% local-policy ceiling. With 3 and 4 arms, exact accuracy is 34.6% and
  25.8%, versus predicted values 33.3% and 25.0%.
- **The required state is output-local.** On both tasks, first-block probes are
  at chance. On the orbit task, MTP changes second-step decoding in the final
  block from 10.5% to 98.5% without changing first-block decoding.
- **Decodability is not use.** The orbit probe is linearly readable, but
  projecting out its class-weight subspace is no worse than projecting a
  random subspace. In contrast, transplanting the hidden state from a valid
  one-entry rule counterfactual changes the prediction by 100 points, while an
  irrelevant edit changes it by 0.
- **Route use is not generic MTP behavior.** A four-layer seed can escape the
  local basin, but the effect does not replicate across two further seeds. A
  1.2M-parameter model still remains in the local basin.
- **Representations have inertia, but their content differs.** After a local
  action solution forms, the final-layer probe remains 98.2% intact over 500
  NTP steps while paired-goal accuracy stays below 8%. After a four-layer route
  forms, the route also remains intact after removal.

The paper's claim is deliberately conditional. MTP can create future-predictive
information. That information can be output-local, rule-conditioned, and causal
to the auxiliary head. None of these facts implies that the backbone learned a
goal-conditioned plan. The distinction matters for interpreting MTP in larger
language models, where aggregate benchmark gains are often much easier to
observe than the computation that produced them.

Operationally, we call a state a plan only when it supports a goal-conditioned
first action: changing the goal alone must change the action, and an
intervention on the state must causally change that action. A future token can
be encoded in the final block and still fail both tests. This definition
reconciles the orbit and Path-Star results: MTP can improve future prediction
without making the requested goal select the first decision. The central lesson
is therefore not that MTP is useless, but that prediction and planning are
different computational achievements.

## 2. Related Work

### 2.1 Multi-token prediction

Gloeckle et al. [2024] train independent future-token heads and keep the shared
backbone. DeepSeek-V3 [2024] uses sequential MTP modules, and Medusa [Cai et
al., 2024] uses multiple draft heads for speculative decoding. LightMTP
[Czinczoll et al., 2026] reduces the parameter cost of latent future
supervision. Ahn et al. [2025] propose joint token prediction with a
representation bottleneck. The mechanistic motivation is recurring: future
targets should make the current hidden state more informative.

Our work does not dispute that future information appears. It asks where the
information appears, whether the output uses it, and whether it depends on the
goal. We use independent marginal heads as the standard MTP baseline and keep
the heads only during training.

Zhong et al. [2026] independently identify structural hallucinations in MTP on
graph navigation and propose LSE-MTP, which grounds latent trajectories with
ground-truth hidden states. Our question is complementary: we introduce a
label-free identification protocol for goal-conditioned route use. LSE-MTP asks
how to ground a trajectory; this paper asks how to tell whether the model uses
the goal when choosing an action at all.

### 2.2 Path-Star and local shortcuts

Bachmann and Nagarajan [2024] identify the Clever Hans Cheat in Path-Star:
teacher forcing makes non-choice nodes predictable from a single local edge.
Frydenlund et al. [2026] show that denser and mixed-hop supervision repairs
much of the learning failure. Our decoy topology keeps the start-to-goal route
but adds unrelated incoming parents to the endpoint. This removes the simplest
reverse-neighbor shortcut while preserving a valid forward route.

The novel measurement in this work is not whether the task is learned. It is
what kind of policy was learned. We introduce the paired-goal and random-goal
controls, which can distinguish a correct route from a valid center neighbor.

### 2.3 What probes establish

Linear probes measure whether a target can be linearly recovered from a chosen
representation. They do not show that the model uses the target. Hewitt and
Liang [2019] emphasize control tasks for probe selectivity, and Ustaomeroglu et
al. [2026] show that probe results can be dominated by target complexity and
capacity. We therefore treat probes as descriptive. Our central evidence is
counterfactual behavior and activation-level interventions.

### 2.4 Internal planning

Ustaomeroglu et al. [2026] find that NTP and MTP models can both exhibit
task-dependent future prediction, with MTP only modestly reducing myopic
behavior. Our results are consistent with this high-level conclusion and add a
failure mode that average MI or accuracy can miss: a model may encode future
tokens in the final block while its first action ignores the goal.

## 3. Tasks and Controlled Counterfactuals

### 3.1 Path-Star with reverse decoys

A graph contains a source center `s`, `A` arms, and `L=4` nodes per arm. The
edge list is shuffled. The query is `(s, t)` where `t` is the endpoint of one
arm. The answer is the `L` nodes from the first arm node through `t`.

To prevent a trivial reverse walk from `t`, we add six random incoming edges to
`t` from nodes outside the true path. The forward chain from `s` remains unique.
All examples use fresh graphs and a 32-token symbolic vocabulary.

For each graph we construct three prompts:

- **original:** query `(s, t)`;
- **paired goal:** query `(s, t')`, where `t'` is the endpoint of a different
  arm;
- **random control:** replace `t` with a node absent from the entire graph.

The paired prompt shares all structural information with the original. A model
that ignores the goal produces the same first step under both prompts. A model
that uses the goal switches to the correct arm. The random prompt controls for
generic sensitivity to endpoint-token identity.

### 3.2 The local-policy ceiling

Let `A` be the number of arms and `L=4`. Suppose a goal-agnostic model chooses
any legal first neighbor. Its first-step accuracy is `1/A`. Once teacher forcing
supplies that neighbor, all remaining `L-1=3` transitions are local and
deterministic. Its expected token accuracy is therefore

```text
((1/A) + 3) / 4,
```

and its exact-path accuracy is `1/A`. For `A=2`, these values are 87.5% and 50%.
For `A=3`, they are 83.3% and 33.3%. For `A=4`, they are 81.25% and 25%.

This law gives a quantitative signature for the local-action trap. A model can
look substantially better than random at the token level while carrying no
goal-conditioned route.

**Proposition 1 (local-policy ceiling).** For a uniformly sampled goal in a
Path-Star task with `A` arms and `L` target nodes, a policy that chooses any
legal first neighbor without reading the goal and then follows the unique
outgoing arm transition has expected token accuracy
`(1/A + L - 1) / L` and exact-path accuracy `1/A`.

*Proof.* The first action is correct with probability `1/A`. Once teacher
forcing supplies that action, the unique outgoing transition along the selected
arm is deterministic, so each remaining `L-1` token is correct with probability
1. Averaging over the `L` supervised positions gives the token expression, and
all `L` positions are correct exactly when the first arm matches the goal.

The proposition is a reachability result, not an optimization theorem. Whether
training converges to this policy remains empirical; our Path-Star experiments
test that question directly.

There is also an objective-level corollary. Once the first arm node is
selected, every later node on that arm is a deterministic function of the
current local state and the graph. Thus, conditional on the first action, later
targets carry no additional information about which arm was requested. Marginal
MTP adds more prediction terms, but those terms can be reduced through local
transitions and do not add a new goal constraint. MTP should be expected to add
route-relevant supervision only when future targets remain conditionally
dependent on the goal or hidden rule after conditioning on the current local
state. The orbit task instead isolates representation sharing: its future rule
is hidden from NTP's immediate target, but it is not a goal-selection task.

**Proposition 2 (goal-information bottleneck).** Let `G` be the queried goal,
`X` the graph and source state, `A` the first action, and `Y_after` the remaining
target sequence. In a single-arm deterministic Path-Star, `Y_after` is a
deterministic function of `X` and `A`. Therefore
`I(G; Y_after | X,A)=0`.

*Proof.* The deterministic map makes the conditional entropy
`H(Y_after | X,A)` zero. By the data-processing inequality, conditioning cannot
increase the mutual information with `G`; hence the conditional goal information
is also zero.

This proposition does not imply that MTP is useless. It implies that marginal
future-token supervision cannot increase the information-theoretic goal signal
beyond what is already needed to select the first action. It can still change
optimization by reshaping the hidden state, which is exactly what our probes and
removal experiments test. MTP can add a new future-state constraint only when
future labels are not deterministic from the local state, or when a joint
bottleneck forces the first action and later targets to be represented together.

**Definition 1 (goal-conditioned route use).** We classify a model as using a
goal-conditioned route only if (i) it selects the correct action for each of two
structurally identical prompts with different goals, (ii) this paired advantage
exceeds an out-of-graph token control, and (iii) a valid goal intervention
changes the output more than the random intervention. Linear decodability alone
does not satisfy the definition.

### 3.3 Permutation orbit

The second task removes visible future targets. The source contains a random
permutation of 12 symbols and one start symbol. The target is the first eight
states of the orbit, where `x[t+1] = permutation[x[t]]`. Apart from `x0`, no
target state is present in the source.

A one-entry rule counterfactual changes the mapping at `x1`. The first state
`x1` stays fixed, while `x2` changes. A control edit swaps two mappings that do
not affect `x0`, `x1`, or `x2`. This allows token-level activation patching to
isolate whether a hidden-state change causally transmits the relevant rule.

## 4. Audit Protocol

### 4.1 Models and training

The primary Path-Star model has two Transformer blocks, width 128, four heads,
FFN width 256, and 308K parameters. The orbit comparison uses the same
architecture. We use AdamW, learning rate `3e-3`, weight decay `0.01`, batch
size 256, and 2000 optimization steps.

MTP uses three independent auxiliary heads, predicting future positions 2, 3,
and 4 from each target-side position. The main head remains the standard
next-token head. At inference, auxiliary heads are discarded and generation is
autoregressive.

The training, evaluation, probe-fit, and probe-test graph sets are disjoint
slices of one unique episode pool. The protocol was frozen in
`predictions*.json` before each analysis. The main Path-Star comparison uses
five seeds; the orbit comparison uses three.

### 4.2 Behavioral measures

- **First-step accuracy:** the first unknown path node.
- **Exact teacher-forced accuracy:** all path or orbit tokens correct.
- **Token accuracy:** mean per-token accuracy.
- **Legal local-move accuracy:** whether the first prediction is an actual
  source neighbor.
- **Paired-goal accuracy:** both original and alternate-goal prompts choose
  their correct first action.
- **Goal sensitivity:** fraction of examples whose first prediction changes
  under the valid endpoint swap.
- **Random sensitivity:** the same fraction under the out-of-graph token.
- **Goal-specific sensitivity:** goal sensitivity minus random sensitivity.

### 4.3 Probes

At the answer-start token, we fit ridge classifiers on residual streams from
every block. Fit and test use disjoint graphs. We report node-class accuracy
and include a shuffled-label probe. For orbit tasks the chance rate is
`1/12=8.3%`; for Path-Star it is `1/32=3.1%`.

Probes are not treated as causal evidence. A probe failure can arise from
non-linear readout, and a probe success can reflect information unused by the
model.

### 4.4 Causal interventions

**Hidden-state transplantation.** For the alternate-goal or alternate-rule
prompt, we run the donor through layer `l`, replace the target prompt's source
residuals by the donor residuals, and continue the forward pass. The difference
between valid-counterfactual and random-control change rates is the
goal-specific patch effect.

**Token-restricted patch.** We repeat the intervention while replacing only
token positions whose source tokens differ. On the orbit task this changes only
the table entries altered by the rule counterfactual.

**Probe-subspace projection.** We project out the top-`r` left singular vectors
of the fitted probe weight matrix from the last-block answer state. A random
orthogonal subspace of equal rank is the control. This tests whether the
probe's coordinates are causally used by the output head.

**Auxiliary-loss removal.** After a solution forms, we disable all MTP losses,
keep the optimizer and NTP objective unchanged, and measure frozen versus
refitted probes for another 500 steps.

## 5. Results

### 5.1 Path-Star learns local action coverage

Table 1 and Figure 1 show the two-layer, five-seed comparison.

**Table 1. Path-Star, two layers, five seeds, 2000 steps.**

| Method | First step | Exact | Token | Legal move | Paired goal | Block-1 probe | Final probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| NTP | 49.6 ± 0.9 | 49.6 ± 0.9 | 87.4 ± 0.2 | 99.9 ± 0.1 | 0.05 ± 0.03 | 9.6 ± 0.6 | 49.6 ± 0.7 |
| MTP | 40.4 ± 14.9 | 37.6 ± 21.0 | 76.9 ± 21.9 | 81.6 ± 29.6 | 5.9 ± 6.7 | 13.5 ± 1.3 | 39.2 ± 14.8 |

NTP converges to the local-action solution in all five seeds. The measured
token accuracy, 87.4%, is almost exactly the predicted 87.5% ceiling. Exact
accuracy is 49.6%, almost exactly 50%. Legal-move accuracy is 99.9%, while
paired-goal accuracy is below 0.1%.

MTP does not improve this regime. It reaches the local-action basin in three of
five seeds; the other two remain below the legal-move ceiling. Conditional on
reaching the basin, its exact and token accuracies are 48.1 ± 1.8% and
87.0 ± 0.4%, indistinguishable from the local-policy ceiling.

![Figure 1](results/paper_figure_1.png)

### 5.2 The arm sweep follows the local-policy law

For converged two-arm runs, exact accuracy is 48.1% against 50%. Increasing the
number of arms to three and four gives 33.6±0.8% and 25.7±0.1% across three
seeds each, against predicted values of 33.3% and 25.0%. Token accuracy is
83.4% and 81.4%, against predicted 83.3% and 81.25%. The local-move rate is
above 99.9% in all three converged settings.

This match is stronger than a qualitative "shortcut" observation. The model's
token-level success is quantitatively predicted by a policy that never reads
the goal.

### 5.3 Counterfactual goals are not causally used

Across the three converged two-layer seeds, transplanting the entire prefix
from a valid alternate-goal prompt changes the first prediction at 67.9%, while
the random out-of-graph control changes it at 70.7%. The goal-specific
difference is -2.5 points. The patched alternate-goal prediction is correct
43.4% of the time, close to the 50% coin-flip rate for choosing an arm.
Restricting the patch to the endpoint token yields a -0.7-point goal-specific
difference.

The model can react to endpoint identity, but it does not map that reaction to
the route. The random control is essential: without it, a 68-point change rate
caused by arbitrary token replacement could be misreported as goal
sensitivity.

The intervention is not intrinsically null. On the four-layer checkpoint that
actually routes, valid-minus-random prefix transplantation is 36.0 points and
patched alternate-goal accuracy is 64.1%. It detects an existing route in the
high-capacity case while rejecting the local action regime in the low-capacity
case.

### 5.4 Orbit: MTP creates a last-layer future state

Both objectives solve the autoregressive orbit exactly. The difference is
where the future state appears.

**Table 2. Orbit, two layers, three seeds, 2000 steps.**

| Method | Exact AR | MTP head x2 | Block-1 x2 probe | Final-block x2 probe |
|---|---:|---:|---:|---:|
| NTP | 100.0 ± 0.0 | — | 8.5 ± 0.3 | 10.5 ± 1.1 |
| MTP | 100.0 ± 0.0 | 98.9 ± 1.6 | 9.7 ± 0.5 | 98.5 ± 2.2 |

Block-1 decodability is at the 8.3% chance level for both methods. MTP places
the second future state in the final block, where its auxiliary head can read
it. The result is not a global shift of planning into early layers.

A 1.25M-parameter, four-layer orbit model reproduces the same pattern across two
seeds: exact accuracy is 100%, block-1 x2 decodability is approximately 8%, and
final-block x2 decodability is approximately 100%. The output-local result is
therefore not limited to the 308K model.

The 113.8M-parameter orbit comparison is converged across two seeds. NTP and
MTP reach 99.5±0.7% and 99.8±0.3% autoregressive exact accuracy. Block-1 x2
probes are 8.4±0.3% for NTP and 8.9±0.1% for MTP. Final-block x2 probes are
12.1±1.4% for NTP and 90.8±9.9% for MTP. Thus the future-predictive state
difference survives an approximately two-order-of-magnitude parameter increase.

### 5.5 Decodability and causal use diverge

Projecting out the rank-8 probe subspace from the orbit's last-block state
changes MTP-x2 accuracy from 100% to 99.9%; a random rank-8 subspace gives
99.6%. The probe directions are therefore not a privileged causal basis for
the trained head.

Activation transplantation gives a different result. Across three seeds, the
valid-minus-random prefix-patch change is 98.9 points, and the patched x2
prediction is correct 98.9% of the time. When the patch is restricted to the
changed source-token positions at block 1, the valid-minus-random change rate
is 46.6 points. At block 2, source-token patches no longer affect the
answer-start state because the rule information has already been aggregated.

This distinction matters for mechanistic claims. A high probe score establishes
that information can be read. Activation transplantation establishes that the
information is routed to the readout.

### 5.6 Depth can break the basin, but not reliably

Two- and three-layer MTP models remain in the local-action basin. A four-layer,
width-128 MTP seed reaches 93.9% first-step accuracy and 61.6% paired-goal
accuracy. Its block-1 probe remains at 13.2% and its arm-choice probe at 48.7%;
the first-block route is absent even when the behavior is correct.

The transition is not reliable. Two further four-layer seeds reach paired-goal
accuracies of 14.6% and 10.7%, effectively the local-policy regime. A
1.2M-parameter, four-layer, width-192 model also remains in the local basin:
paired-goal accuracy is 7.4%, exact accuracy is 49.2%, and block-1 first-step
probe accuracy is 9.9%. Parameter count alone does not select the route.

![Figure 2](results/paper_figure_2.png)

### 5.7 Inertia depends on what was learned

**Local-action state.** At step 2000, a two-layer MTP model has 99.4%
legal-move accuracy and 49.0% final-block first-step probe accuracy. We remove
MTP and continue NTP for 500 steps. The local-move rate rises to 100%, the
refitted probe is 50.4%, and the frozen probe is 48.1% (98.2% of its original
accuracy). Paired-goal accuracy remains 7.8%, and goal-specific sensitivity is
-2.4 points. The local-action state has inertia; no goal state appears.

**Route state.** A four-layer seed reaches 93.3% first-step accuracy and 56.3%
paired-goal accuracy at step 2000. We remove MTP and continue NTP for 500 steps.
First-step accuracy becomes 95.2%, paired-goal accuracy 59.9%, and the
goal-specific patch sensitivity 35.1 points. The frozen final-block probe
remains 91.7%. Once the route is learned, it also has inertia.

Thus a blank "does the feature persist?" test is underspecified. Both a
goal-agnostic local action and a goal-conditioned route can persist. What
matters is which state was installed before removal.

### 5.8 Head ablation shows distributed route use

We zero one attention head at a time and recompute both goal-swapped prompts.
Across three converged local two-layer models, no head ablation increases
paired-goal accuracy by more than one percentage point over its own baseline.
In the four-layer route model, no single head is the planner: after most head
ablations first-step accuracy remains above 90%. The main exception is block-1
head 2, whose removal drops first-step accuracy to 17.8%. The route is therefore
distributed and partly redundant rather than localized to one induction-style
head.

### 5.9 Corrected RITF still admits the local-action basin

Our first ranking implementation incorrectly reused the final semantic output
head. We corrected it to follow the architecture in the appendix of Frydenlund
et al. [2026]: the ranking head reads the second-to-last-layer hidden state,
uses a separate projection, and applies Plackett-Luce renormalization after each
ranked token.

The corrected four-layer model reaches 49.2% exact accuracy and 99.95%
legal-move accuracy, but only 0.34% paired-goal accuracy. The block-1 arm probe
is 50.2%; the first-step decision state appears only at the final block.

This remains a reduced reproduction: it does not use the external node-list
tokenization or graph scale. The result therefore does not contradict the
original paper's aggregate scaling claim. It shows that the local-action
confound survives a corrected RITF-style objective in this controlled topology.

## 6. Discussion

### 6.1 Token accuracy is not evidence of planning

The local-policy law explains why token-level accuracy can be high while exact
control is at chance. In a four-step two-arm task, three deterministic
post-choice transitions outnumber the single goal-dependent choice. A model can
learn the three local transitions and receive 87.5% token accuracy without
reading the endpoint.

This is a practical warning for MTP evaluations. A future-token head can be
accurate because the future token is visible, locally reachable, or
deterministically implied by a teacher-forced prefix. Evaluation should include
paired counterfactuals and a random-token control.

### 6.2 MTP can create predictive information without goal routing

The orbit task shows that standard MTP does create a future-predictive state:
the final block encodes `x2` almost perfectly, while NTP does not. The causal
rule patch confirms that this state changes the MTP prediction in the expected
direction. This is a positive result for MTP as a predictive architecture.

The Path-Star result shows the missing ingredient. A future head can be
perfectly correct about a visible endpoint and a locally identifiable neighbor
without solving the first decision. The presence of a future-predictive state
therefore does not imply a goal-conditioned plan.

### 6.3 Output-local computation

Across 2-, 3-, and 4-layer Path-Star models, and across the 2-layer orbit
model, first-block probes do not recover the behavioral decision. The useful
decision state appears in the final block that feeds the output head. This is
consistent with an output-local predictive circuit rather than a global
workspace that plans before acting.

The result does not say that early blocks are computation-free. The causal
token patch shows that early rule information is aggregated and propagates to
the final block. It says that early residual coordinates are not a portable
decision representation.

### 6.4 Depth and initialization

Four layers can break the local basin in one seed, but not in the next two. A
1.2M-parameter model remains local. The correct conclusion is not "MTP needs
four layers"; it is that the objective has multiple attractors whose basins
depend on depth, initialization, and data ordering. This metastability should
be reported explicitly in small-model planning studies.

### 6.5 From audit to design

The results support three practical conclusions. First, a planning benchmark
should not be summarized by token or exact-path accuracy alone. It should
report paired goals, an out-of-graph control, and an intervention showing
whether the goal information is causally routed to the first decision.

Second, a future-predictive state should not be renamed a plan merely because
it is linearly decodable. In our orbit task, MTP creates a real and causally
used future state, but that state is output-local and does not supply an early
workspace for the first action.

Third, if goal-conditioned planning is the target, the objective must make the
goal affect the decision pathway. Additional marginal future heads are
insufficient in our controlled tasks. This is a design constraint, not evidence
that a particular goal-conditioned architecture will succeed: the experiments
show what is missing, but do not establish which training intervention removes
the bottleneck.

## 7. Limitations

- Path-Star route experiments use synthetic symbolic tasks and models up to
  1.25M parameters. The output-local orbit result is also tested at 113.8M.
  Neither result establishes the same mechanism at 7B or 70B scale or on
  natural-language planning.
- The main behavioral comparison uses five seeds; activation interventions use
  a selected converged seed because interventions require a learned state.
- The linear probe is deliberately conservative. A non-linear or relational
  probe could recover additional information; this would not invalidate the
  behavioral counterfactual.
- The corrected RITF-style baseline still differs from the external data
  pipeline, node-list tokenization, and graph scale.
- All MTP experiments use independent marginal future heads. The reduced
  RITF-style comparison is not a substitute for chained, joint-bottleneck, or
  otherwise structurally different MTP objectives.
- The decoy graph is intentionally adversarial. It is a stress test for the
  claim that future-token loss implies goal-conditioned planning, not a
  substitute for standard language modeling benchmarks.

## 8. Conclusion

We asked whether an MTP improvement on a planning task demonstrates a
goal-conditioned plan. In our controlled tests, the answer is no. Aggregate
accuracy can be produced by goal-agnostic local coverage, and MTP can create an
output-local predictive state without installing an early plan. The useful
distinction is not whether future information exists, but whether the requested
goal selects and causally controls the first action.

Our central claim is consequently narrower than "MTP cannot plan": planning
must be measured as goal-dependent causal use, not inferred from token
accuracy. The paired-goal, random-control, probe, intervention, and removal
protocol turns that statement into a reusable audit. It also identifies the
missing ingredient for design: future supervision supplies prediction, while
goal-conditioned routing must be supplied and tested separately. These claims
are bounded to the symbolic Path-Star and orbit tasks and the model scales
reported above.

## 9. Reproducibility

- Preregistration and prediction logs: `predictions*.json`.
- Path-Star and orbit generator: `pilot.py`.
- Activation interventions: `interventions.py`.
- Aggregate statistics and figures: `analyze.py`.
- Complete run logs: `results/runs.jsonl` and `results/*.json`.
- Final aggregate table: `results/final_summary.md`.

Every run refuses to overwrite an observed result. Train, evaluation,
probe-fit, and probe-test graphs are disjoint.

## References

- Bachmann, G. and Nagarajan, V. The Pitfalls of Next-Token Prediction. ICML,
  2024. https://arxiv.org/abs/2403.06963
- Gloeckle, F. et al. Better & Faster Large Language Models via Multi-token
  Prediction. ICML, 2024. https://arxiv.org/abs/2404.19737
- DeepSeek-AI. DeepSeek-V3 Technical Report. 2024.
  https://arxiv.org/abs/2412.19437
- Cai, T. et al. Medusa: Simple LLM Inference Acceleration Framework with
  Multiple Decoding Heads. 2024. https://arxiv.org/abs/2401.10774
- Hewitt, J. and Liang, P. Designing and Interpreting Probes with Control
  Tasks. EMNLP, 2019. https://arxiv.org/abs/1909.03368
- Ahn, K., Lamb, A., and Langford, J. Efficient Joint Prediction of Multiple
  Future Tokens. 2025. https://arxiv.org/abs/2503.21801
- Ustaomeroglu, M. et al. Internal Planning in Language Models:
  Characterizing Horizon and Branch Awareness. 2026.
  https://arxiv.org/abs/2509.25260
- Frydenlund, A. et al. Multi-Token Prediction and Alternative Tokenization
  Improve Learning Latent Multi-Hop Graph Search at Scale. 2026.
  https://arxiv.org/abs/2610.31439
- Czinczoll, T. et al. LightMTP: Lightweight Latent Multi-Token Prediction.
  2026. https://arxiv.org/abs/2610.06031
- Reasoning with Latent Tokens in Diffusion Language Models. 2026.
  https://arxiv.org/abs/2602.03769
- Zhong, Q. et al. Toward Consistent World Models with Multi-Token Prediction
  and Latent Semantic Enhancement. 2026.
  https://arxiv.org/abs/2604.06155
