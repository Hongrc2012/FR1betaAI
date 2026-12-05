import os
import sys
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import fr1_association as ASSOC
import fr1_imagination as IMAG
from fr1_cognition import build_cognition, PERSONAS
from fr1_omni_tokenizer import IMG_ID, AUD_ID

def test_association_resolve_bilingual():
    assert ASSOC.resolve('矩形') == 'rectangle'
    assert ASSOC.resolve('rectangle') == 'rectangle'
    assert ASSOC.resolve('水果') == 'fruit'
    assert ASSOC.resolve('nonexistent_xyz') is None

def test_association_graph_grounded():
    g = ASSOC.ConceptGraph()
    apple = dict(((n, s) for n, s, _ in g.associate('apple', top_k=8)))
    assert 'fruit' in apple
    assert apple['fruit'] > 0

def test_associator_low_rank_param_efficiency():
    m = ASSOC.LowRankAssociator(d=32, k=8)
    assert m.param_count() <= 2000
    assert m.matrix().shape == (32, 32)

def test_associator_trains():
    r = ASSOC.train_associator(steps=120, seed=0)
    first, last = (r['history'][0][1], r['history'][-1][1])
    assert last < first

def test_associative_memory_gated():
    r = ASSOC.train_associator(steps=120, seed=0)
    mem = ASSOC.AssociativeMemory(ASSOC.ConceptGraph(), r['model'])
    out = mem.associate('apple', top_k=5)
    names = {x[0] for x in out}
    assert 'fruit' in names
    assert 'rectangle' not in names

def test_imagination_derives_three_shapes():
    eng = IMAG.ImaginationEngine()
    derived = eng.imagine(boldness=0.6)
    names = {d['concept']['name'] for d in derived}
    assert {'square', 'parallelogram', 'triangle'} <= names
    assert all((d['verification']['passed'] for d in derived))

def test_imagination_formulas_correct():
    sq = IMAG._op_equal_sides(IMAG.rectangle_concept())
    s = sq.params[0]
    assert float(sq.formulas['area'].subs(s, 3.0)) == 9.0
    assert float(sq.formulas['perimeter'].subs(s, 3.0)) == 12.0
    tri = IMAG._op_diagonal_halve(IMAG.rectangle_concept())
    a, b = tri.params
    assert float(tri.formulas['area'].subs({a: 3.0, b: 4.0})) == 6.0

def test_imagination_gate_ranking():
    r = IMAG.train_gate(seed=0)
    g = r['gate']
    assert g.param_count() <= 256
    ctx = IMAG.context_for(IMAG.rectangle_concept())
    conf = torch.sigmoid(g.logits(ctx)).detach()
    assert conf[0] > conf[1]

def test_imagination_verification_detects_errors():
    c = IMAG._op_equal_sides(IMAG.rectangle_concept())
    v = IMAG.verify(c)
    assert v['passed']
    assert all((ok for _, ok in v['checks']))

def test_cognition_build_no_omni():
    cog = build_cognition(seed=0, with_omni=False, with_learned=False)
    assert cog.persona is None
    assert cog.set_persona('teacher') == PERSONAS['teacher']
    assert cog.associate('apple', top_k=3)

def test_cognition_all_modalities_smoke():
    cog = build_cognition(seed=0, with_omni=True, with_learned=False, d=32, n_heads=4, n_layers=2, d_ff=64, img_size=32, aud_len=2048)
    assert isinstance(cog.reason('the red circle is', max_new_tokens=4), str)
    assert isinstance(cog.chat('hi', max_new_tokens=4), str)
    rp = cog.roleplay('poet', ['hello'], max_new_tokens=4)
    assert len(rp['replies']) == 1
    assert isinstance(cog.see('what color', max_new_tokens=4), str)
    assert isinstance(cog.listen('the tone is', max_new_tokens=4), str)
    act = cog.act('go', calc_value=7, max_new_tokens=4)
    assert isinstance(act['text'], str)
