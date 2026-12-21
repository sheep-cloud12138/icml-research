from pathlib import Path
import re
p = Path('research/predictions.yaml')
text = p.read_text(encoding='utf-8')

observed = {
'E30_orbit_invariance_formal': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/orbit_e30_full.json"
      canonical_seen: 0.8231
      canonical_unseen: 0.8231
      random_seen: 0.5278
      random_unseen: 0.3349
      canonical_true_false_unknown: [0.8600, 0.7290, 0.8803]
      random_true_false_unknown: [0.6267, 0.6543, 0.3023]
      gbm_canonical_balanced: 0.8400
      canonical_fold_means: [0.8290, 0.8230, 0.8810, 0.7480, 0.8350]
      random_fold_means: [0.5170, 0.4780, 0.5230, 0.5510, 0.5690]
      group_bootstrap_diff_ci95: [0.2561, 0.3848]
    prediction_status:
      E30-P1: pass
      E30-P2: fail
      E30-P3: pass
      E30-P4: pass
      E30-P5: pass
    verdict: >-
      P1, P3, P4, and P5 pass. P2 fails: random training is not a constant UNKNOWN
      predictor; it reaches 0.528 balanced accuracy and keeps substantial TRUE/FALSE
      recall while UNKNOWN recall is only 0.302. The canonical-minus-random gap is
      0.295 overall and 0.318 in the paired group bootstrap, lower bound 0.256.
      The decisive result is unseen-name collapse of the random model (0.528 to
      0.335) versus no change for canonicalization (0.823).''',
'E31_orbit_factorization': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/orbit_e31_full.json"
      balanced_by_factor: {random_random: 0.5122, canonical_random: 0.6494, random_canonical: 0.9069, canonical_canonical: 0.8259}
      unknown_recall_by_factor: {random_random: 0.2483, canonical_random: 0.5156, random_canonical: 0.8789, canonical_canonical: 0.8750}
    prediction_status:
      E31-P1: fail
      E31-P2: fail
      E31-P3: fail
    verdict: >-
      The pre-registered factorial predictions fail, and the failure is informative.
      Fact-order canonicalization is not a small perturbation: with random symbols
      it raises balanced accuracy from 0.512 to 0.907. Symbol canonicalization alone
      raises it only to 0.649, and adding it to canonical facts lowers seen-name
      accuracy from 0.907 to 0.826. The two nuisances therefore behave asymmetrically;
      the name-only test in E35 is needed to see the benefit of symbol invariance.''',
'E32_pythia_orbit_replication': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/pythia_orbit.json"
      canonical_seen: 0.8264
      canonical_unseen: 0.8264
      random_seen: 0.7708
      random_unseen: 0.6736
      random_drop: 0.0972
      canonical_minus_random_seen: 0.0556
      per_seed_canonical_minus_random_seen: [0.0250, 0.0000, 0.1458]
    prediction_status:
      E32-P1: pass
      E32-P2: fail
      E32-P3: fail
    verdict: >-
      P1 passes, but the pretrained model is less name-bound than the tiny encoder:
      random Pythia reaches 0.771 seen and 0.674 unseen, not at most 0.45, and the
      mean canonical-minus-random gap is 0.056 rather than 0.12. The direction is
      consistent on unseen names (0.826 versus 0.674), but external validity is
      heterogeneous and the paper must not claim a universal collapse.''',
'E33_orbit_structural_ood': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/e33_five_element.json"
      random_four_balanced: 0.5133
      random_five_balanced: 0.4633
      canonical_four_balanced: 0.8289
      canonical_five_balanced: 0.6589
      canonical_five_drop: 0.1700
      random_five_unknown_rate: 0.5700
      five_element_counts: {true: 120, false: 120, unknown: 120}
    prediction_status:
      E33-P1: pass
      E33-P2: pass
      E33-P3: fail
    verdict: >-
      Canonicalization transfers to five-element structures: 0.659 versus 0.463,
      a 0.196 gap, and its drop is 0.170. P3 fails because random training predicts
      UNKNOWN on 0.570, not 0.700, of five-element examples. The structural result
      is positive but the random model is not a pure constant predictor.''',
'E34_symbol_name_ood': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/orbit_e30_full.json"
      canonical_seen: 0.8231
      canonical_unseen: 0.8231
      canonical_drop: 0.0000
      random_seen: 0.5278
      random_unseen: 0.3349
      random_drop: 0.1929
      unseen_canonical_minus_random: 0.4882
    prediction_status:
      E34-P1: pass
      E34-P2: pass
      E34-P3: pass
    verdict: >-
      All three name-OOD predictions pass. The random model loses 0.193 balanced
      accuracy when names 0-3 are replaced by 4-7; the canonical model loses nothing;
      the unseen-name gap is 0.488.''',
'E35_name_invariance_by_factor': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/e36_transfer.json"
      random_symbols_canonical_facts_seen: 0.905
      random_symbols_canonical_facts_unseen: 0.349
      random_symbols_canonical_facts_drop: 0.556
      canonical_symbols_canonical_facts_seen: 0.826
      canonical_symbols_canonical_facts_unseen: 0.826
      canonical_symbols_canonical_facts_drop: 0.000
      unseen_canonical_minus_random: 0.477
    prediction_status:
      E35-P1: pass
      E35-P2: pass
      E35-P3: pass
    verdict: >-
      All three factorial name-OOD predictions pass. Random symbol names with
      canonical fact order achieve the best seen-name accuracy (0.905) but collapse
      to 0.349 on unseen names. Canonical symbols keep 0.826 on both. This is why
      the asymmetric recipe must canonicalize symbols at inference even when it
      does not canonicalize them during training.''',
'E36_representation_transfer': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/e36_transfer.json"
      random_random_native_seen: 0.512
      random_random_canonical_test_seen: 0.489
      canonical_canonical_native_seen: 0.826
      canonical_canonical_random_test_seen: 0.330
      random_canonical_native_seen: 0.905
      random_canonical_canonical_test_seen: 0.871
      random_canonical_random_test_unseen: 0.349
      canonical_random_native_seen: 0.648
      max_ensemble_minus_single: 0.0355
    prediction_status:
      E36-P1: fail
      E36-P2: pass
      E36-P3: pass
      E36-P4: fail
    verdict: >-
      Test-time canonicalization alone does not rescue a model trained with both
      nuisances randomized: it changes 0.512 to 0.489. It does rescue the
      random-symbol/canonical-fact model, raising its canonical test accuracy to
      0.871 while the same checkpoint remains at 0.349 on random unseen names.
      Averaging eight variants helps by at most 0.036, so the result is not an
      inference-time ensembling artifact.''',
'E37_prompt_group_split': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/orbit_e37_prompt.json"
      random_seen: 0.5408
      random_unseen: 0.3378
      canonical_seen: 0.7364
      canonical_unseen: 0.7364
      canonical_minus_random_seen: 0.1956
      random_drop: 0.2030
    prediction_status:
      E37-P1: pass
      E37-P2: pass
      E37-P3: pass
    verdict: >-
      All three prompt-group predictions pass. The stricter split lowers canonical
      accuracy to 0.736 but keeps a 0.196 gap; the random model still falls to 0.338
      on unseen names. The main result is not an artifact of fact-set-only grouping.''',
'E38_latin_square_replication': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/latin_orbit_full.json"
      random_balanced: 0.3570
      canonical_balanced: 0.5669
      canonical_minus_random: 0.2099
      canonical_unknown_recall: 0.7680
      random_unknown_recall: 0.4773
      canonical_true_false: [0.5477, 0.3850]
      random_true_false: [0.3067, 0.2870]
      canonical_groups: 2068
    prediction_status:
      E38-P1: pass
      E38-P2: fail
      E38-P3: pass
    verdict: >-
      The direction replicates on a second exact task: canonicalization improves
      balanced accuracy by 0.210 and UNKNOWN recall by 0.291. P2 fails on absolute
      accuracy (0.567, below 0.650); the Latin-square task is substantially harder
      than the poset task for this tiny model, so we report it as directional and
      do not use it to support a high-accuracy claim.''',
'E39_asymmetric_recipe_structural_ood': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/e39_recipe_ood.json"
      four_balanced: 0.8811
      five_balanced: 0.7061
      five_true_false_unknown: [0.7700, 0.7033, 0.6450]
      five_drop: 0.1750
      canonical_five_balanced: 0.6589
      random_five_balanced: 0.4633
    prediction_status:
      E39-P1: pass
      E39-P2: pass
      E39-P3: pass
    verdict: >-
      All three predictions pass. Random symbols plus canonical facts during
      training, followed by canonical symbols and facts at test, reaches 0.706 on
      five-element structures. It is 0.047 above full canonicalization and 0.243
      above random/random training. The asymmetric recipe is the strongest
      structural-OOD condition in the study.''',
'E40_pythia_asymmetric_recipe': '''    observed:
      run_date: "2026-11-02"
      output: "research/results/pythia_recipe.json"
      asymmetric_seen: 0.789
      asymmetric_unseen: 0.789
      random_seen: 0.771
      canonical_seen: 0.826
      asymmetric_minus_random_seen: 0.018
      asymmetric_minus_canonical_seen: -0.037
    prediction_status:
      E40-P1: pass
      E40-P2: fail
      E40-P3: pass
    verdict: >-
      P1 and P3 pass, but P2 fails: the asymmetric recipe reaches 0.789 seen-name
      accuracy, only 0.018 above random/random Pythia, and remains 0.037 below
      full canonicalization. Pythia is already less name-bound than the tiny model,
      so the recipe is directionally useful but not a large external gain.''',
}

def block_bounds(name):
    start = text.index('  ' + name + ':')
    m = re.search(r'^  E\d+_[^:]+:', text[start+1:], re.M)
    end = start + 1 + m.start() if m else len(text)
    return start, end

for name, obs in observed.items():
    s, e = block_bounds(name)
    block = text[s:e]
    block = block.replace('status: planned', 'status: completed', 1)
    block = block.replace('    observed: null\n', obs + '\n', 1)
    block = block.replace('    verdict: pending\n', '', 1)
    text = text[:s] + block + text[e:]

p.write_text(text, encoding='utf-8')
print('updated', len(observed), 'blocks')
