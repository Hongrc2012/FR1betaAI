import os
import sys
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import fr1_concepts as CONCEPTS
import fr1_experiment as EXP
import fr1_objectives as OBJ
import fr1_ood as OOD
import fr1_probes as PROBES
import fr1_spec as SPEC
import fr1_staged as STAGED
import fr1_unfreeze as UNFREEZE
from fr1_online import OnlineLearner
from fr1_scale import instantiate
from fr1_spec import SEED

@pytest.fixture(scope='module')
def corpus():
    return CONCEPTS.ConceptCorpus(seed=SEED)

def test_spec_constants():
    assert SPEC.MOD == 64
    assert SPEC.VOCAB_SIZE == 120
    assert len(SPEC.BASE_CONCEPTS) == 6
    assert len(SPEC.NOVEL_CONCEPTS) == 2
    assert SPEC.CURRICULUM['train_ordered'] is False

def test_concepts_no_leakage(corpus):
    assert all((v == 0 for v in corpus.leakage.values()))

def test_make_sample_semantics():
    s = CONCEPTS.make_sample(5, ('INC1',))
    assert s['x'] == 5 and s['y'] == 6
    s2 = CONCEPTS.make_sample(5, ('INC1', 'INC1'))
    assert s2['y'] == 7
    s3 = CONCEPTS.make_sample(63, ('INC1',))
    assert s3['y'] == 0

def test_exact_match_oracle():
    r = CONCEPTS.verify_exact_match_space()
    assert r['passed'] and r['acc'] == 1.0

def test_structured_digits_monotone():
    m = instantiate('mechanism', seed=SEED)['model']
    info = CONCEPTS.init_structured_digits(m, mode='thermo', scale=0.1)
    v = CONCEPTS.verify_digit_encoding(m)
    assert v['installed'] and v['monotone']
    assert info['n_digits'] == 64

def test_expanded_ood_no_leakage(corpus):
    exp = OOD.build_expanded_ood()
    rep = OOD.verify_zero_leakage(corpus, exp)
    assert rep['passed']
    assert len(exp['ood_expanded']) == 704
    assert len(exp['ood_single']) == 96

def test_by_concept_report(corpus):
    exp = OOD.build_expanded_ood()

    def match_fn(samples):
        return dict(correct=len(samples), n=len(samples))
    r = OOD.by_concept_report(match_fn, exp)
    assert set(r['rows']) == set(SPEC.BASE_CONCEPTS)
    assert all((v['acc'] == 1.0 for v in r['rows'].values()))

def test_analogy_zero_leakage():
    anal = PROBES.build_analogy()
    r = PROBES.analogy_zero_leakage(anal)
    assert r['passed']

def test_intermediate_2step():
    d = PROBES.build_intermediate_2step()
    assert len(d['two_step']) > 0
    b = PROBES.intermediate_baselines(d)
    assert 0.0 <= b['copy_x'] <= 1.0

def test_staged_stream_no_leakage(corpus):
    stream = STAGED.staged_stage0_stream(corpus, steps=12, batch=8, seed=SEED, levels=__import__('fr1_spec_codec').CURRICULUM['staged_levels'])
    assert len(stream) == 12
    r = STAGED.verify_staged_no_leakage(corpus, stream)
    assert r['passed']

def test_objectives_loss_and_anchor():
    m = instantiate('mechanism', seed=SEED)['model']
    CONCEPTS.init_structured_digits(m, mode='thermo', scale=0.1)
    w0 = OBJ.snapshot_digit_rows(m)
    ids = CONCEPTS.ids_from_samples((corpus := CONCEPTS.ConceptCorpus(seed=SEED).single_train[:8]))
    loss, parts = OBJ.y_position_loss_f1(m, ids, objective='ce+tied_cross', lam=0.1, w0=w0)
    assert torch.isfinite(loss)
    assert 'ce' in parts and 'cross' in parts
    assert OBJ.pair_indices() == list(range(16))

def test_unfreezer_ladder():
    r = UNFREEZE.selfcheck()
    assert r['ladder']['strictly_increasing']
    assert r['ladder']['final_full']
    assert r['ladder']['lr_descending']

def test_online_learner_update():
    m = instantiate('mechanism', seed=SEED)['model']
    CONCEPTS.init_structured_digits(m, mode='thermo', scale=0.1)
    corpus = CONCEPTS.ConceptCorpus(seed=SEED)
    learner = OnlineLearner(m, corpus, strategy='naive', lr=0.001, device='cpu', seed=SEED)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    ids = CONCEPTS.ids_from_samples(corpus.single_train[:8])
    learner.y_position_loss(m, ids).backward()
    learner.opt.step()
    changed = sum((1 for n, p in m.named_parameters() if not torch.equal(before[n], p.detach())))
    assert changed > 0

def test_group_prefix_coverage():
    r = UNFREEZE.probe_groups(instantiate('mechanism', seed=SEED)['model'], EXP.GROUP_PREFIXES)
    assert r['fully_covered']
    assert r['n_params_covered'] == r['n_total']

def test_fingerprints_deterministic():
    a = EXP.experiment_fingerprint()
    b = EXP.experiment_fingerprint()
    assert a == b and len(a) == 64
    g = __import__('fr1_spec_gate').gate2_fingerprint()
    assert len(g) == 64
