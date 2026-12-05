import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import fr1_input_prior as IP
from fr1_basecore import instantiate_v101
from fr1_spec import MOD, NUM_HI, NUM_LO

def _digit_rows(m):
    return m.tok_low.weight[NUM_LO:NUM_HI].detach().clone()

def test_unseen_digit_rows_deterministic_isomorphic():
    m = instantiate_v101(seed=0)['model']
    IP.install_input_prior(m, mode='log2bit')
    rows = _digit_rows(m)
    for v in range(MOD):
        exp = IP.prior_vector(v, mode='log2bit', k=m.k)
        assert torch.allclose(rows[v], exp, atol=1e-06)
    seen = rows[:48]
    unseen = rows[48:]
    for i in range(16):
        assert torch.allclose(unseen[i], IP.prior_vector(48 + i, mode='log2bit', k=m.k), atol=1e-06)

def test_digit_consistency_guard_blocks_gradient():
    m = instantiate_v101(seed=0)['model']
    guard = IP.DigitConsistencyGuard(m, mode='log2bit').install()
    ids = torch.randint(0, 120, (2, 6))
    m.zero_grad()
    m.forward(ids)['logits'].mean().backward()
    g = m.tok_low.weight.grad[NUM_LO:NUM_HI]
    assert torch.count_nonzero(g) == 0
    guard.close()

def test_guard_keeps_rows_fixed_after_step():
    m = instantiate_v101(seed=0)['model']
    guard = IP.DigitConsistencyGuard(m, mode='log2bit').install()
    before = _digit_rows(m)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.001)
    ids = torch.randint(0, 120, (2, 6))
    m.zero_grad()
    m.forward(ids)['logits'].mean().backward()
    opt.step()
    guard.post_step()
    after = _digit_rows(m)
    assert torch.allclose(before, after, atol=1e-06)
    v = guard.verify()
    assert v['digit_rows_unchanged'] and v['all_v_deterministic_formula']
    guard.close()

def test_tied_embedding_all_rows_receive_output_grad():
    m = instantiate_v101(seed=0)['model']
    IP.install_input_prior(m, mode='log2bit')
    ids = torch.randint(0, 120, (4, 6))
    m.zero_grad()
    m.forward(ids)['logits'].mean().backward()
    g = m.tok_low.weight.grad[NUM_LO:NUM_HI]
    nonzero = (g.abs().sum(1) > 1e-12).sum().item()
    assert nonzero == MOD

def test_prior_properties():
    r = IP.verify_prior_properties(mode='log2bit', k=256)
    assert r['passed']
    assert r['injective'] and r['thermo_monotone'] and r['deterministic']
    assert r['unseen_x_isomorphic']
