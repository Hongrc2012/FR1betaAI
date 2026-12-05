import math
import os
import sys
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from fr1_basecore import Beta1LMV101, GroupAdaptiveClipper, StackedChaoticCoreV101, instantiate_v101
from fr1_chaos import CoupledMapLattice, DynamicsFiLM, GatedChaoticCell, R_CHAOS_ONSET, R_EDGE, _tau_scalar, effective_r
from fr1_chaos_core import StackedChaoticCore
from fr1_stream_lm import Beta1LM
from fr1_chaotic_lm import ChaoticLM
V = 120

@pytest.fixture(scope='module')
def model():
    m = instantiate_v101(seed=0)['model']
    m.eval()
    return m

def test_instantiate_params():
    inst = instantiate_v101(seed=0)
    assert inst['params'] == inst['model'].param_count()
    assert inst['params'] == 1932432
    assert inst['build'] == 'FR1beta107'

def test_config_roundtrip(model):
    cfg = model.config()
    m2 = Beta1LMV101.from_config(cfg)
    assert m2.param_count() == model.param_count()
    sd = model.state_dict()
    m2.load_state_dict(sd, strict=True)

def test_checkpoint_strict_load():
    path = os.path.join(ROOT, 'uai_reason_fr1base.pt')
    if not os.path.exists(path):
        pytest.skip('checkpoint not present')
    blob = torch.load(path, map_location='cpu', weights_only=False)
    m = Beta1LMV101.from_config(blob['info']['cfg'])
    res = m.load_state_dict(blob['state'], strict=True)
    assert not res.missing_keys and (not res.unexpected_keys)

def test_forward_shapes(model):
    ids = torch.randint(0, V, (4, 10))
    out = model.forward(ids, ordered=True)
    assert out['logits'].shape == (4, 10, V)
    assert out['lambdas'].shape == (10,)
    assert out['streams'].shape[0] == 4
    assert torch.isfinite(out['logits']).all()

def test_forward_hidden_matches_logits(model):
    ids = torch.randint(0, V, (2, 8))
    with torch.no_grad():
        h, _ = model.forward_hidden(ids, ordered=True)
        out = model.forward(ids, ordered=True)
    assert h.shape == (2, 8, model.d)
    assert torch.isfinite(h).all()
    assert out['logits'].shape == (2, 8, V)

def test_empty_sequence_forward(model):
    ids = torch.zeros(2, 0, dtype=torch.long)
    out = model.forward(ids)
    assert out['logits'].shape == (2, 0, V)
    assert out['lambdas'].numel() == 0
    h, _ = model.forward_hidden(ids)
    assert h.shape == (2, 0, model.d)

def test_backward_finite(model):
    m = Beta1LMV101.from_config(model.config())
    ids = torch.randint(0, V, (2, 6))
    out = m.forward(ids)
    out['logits'].mean().backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads
    assert all((torch.isfinite(g).all() for g in grads))

def test_generate_determinism(model):
    a = model.generate([2, 10, 100], max_new_tokens=12, seed=7)
    b = model.generate([2, 10, 100], max_new_tokens=12, seed=7)
    assert a['ids'] == b['ids']
    assert len(a['new_tokens']) <= 12

def test_generate_eos_and_limit(model):
    r = model.generate([2] * (model.max_pos + 10), max_new_tokens=8)
    assert len(r['ids']) <= model.max_pos
    r2 = model.generate([2, 3], max_new_tokens=model.max_pos + 20)
    assert len(r2['ids']) <= model.max_pos

def test_generation_respects_max_pos_on_other_models():
    b1 = Beta1LM(vocab_size=V, d_belief=32, embed_rank=16, max_pos=16, chaos_rank=16, n_layers=2)
    b1.eval()
    r = b1.generate([2] * 20, max_new_tokens=10)
    assert len(r['ids']) <= 16
    clm = ChaoticLM(vocab_size=V, d_belief=32, embed_rank=16, max_pos=16, chaos_rank=16)
    clm.eval()
    r = clm.generate([2] * 20, max_new_tokens=10)
    assert len(r['ids']) <= 16

def test_start_pos_validation(model):
    ids = torch.randint(0, V, (1, 4))
    with pytest.raises(ValueError):
        model.forward(ids, start_pos=model.max_pos - 1)

def test_half_precision_forward():
    m = instantiate_v101(seed=0)['model'].half()
    ids = torch.randint(0, V, (2, 4))
    out = m.forward(ids)
    assert out['logits'].dtype == torch.float16
    assert torch.isfinite(out['logits']).all()

def test_group_prefixes():
    from fr1_basecore import group_prefixes
    g = group_prefixes(4)
    assert set(g) == {'IO', 'CELL0', 'CELL1', 'CELL2', 'CELL3', 'INTER0', 'INTER1', 'INTER2', 'HEAD'}

def test_group_adaptive_clipper(model):
    clipper = GroupAdaptiveClipper(model, n_layers=4)
    ids = torch.randint(0, V, (2, 4))
    model.zero_grad()
    model.forward(ids)['logits'].mean().backward()
    info = clipper.step(model)
    assert info['n_groups'] > 0
    assert 0.0 <= info['clipped_frac'] <= 1.0
    assert torch.isfinite(model.tok_low.weight.grad).all()

def test_effective_r_shapes_and_bounds():
    r = torch.tensor([R_EDGE, 3.9])
    tau = torch.tensor([0.1, -0.1])
    a = effective_r(r)
    b = effective_r(r, tau)
    c = effective_r(r, tau, ordered=True)
    assert a.shape == r.shape
    assert b.shape == (2, 2)
    assert c.shape == (2, 2)
    assert (c >= 2.0).all() and (c <= R_CHAOS_ONSET).all()

def test_tau_scalar_fastpath_no_copy():
    t = torch.tensor([0.1, 0.2], dtype=torch.float32)
    r = _tau_scalar(t, dtype=torch.float32, device=torch.device('cpu'))
    assert r.data_ptr() == t.data_ptr()
    assert torch.allclose(r, t.unsqueeze(-1))

def test_film_and_cml():
    film = DynamicsFiLM(8, 32)
    g, b, t = film(torch.randn(3, 8))
    assert g.shape == (3, 32) and b.shape == (3, 32) and (t.shape == (3, 32))
    cml = CoupledMapLattice(32, 32)
    h = cml.to_state(torch.randn(2, 32))
    ht, eps, sync, xs = cml.step(h, torch.randn(2, 32), t[:2])
    assert ht.shape == (2, 32)
    assert torch.isfinite(ht).all()
    assert torch.isfinite(sync).all()

def test_core_param_count():
    core = StackedChaoticCore(d=64, ctx_dim=64, rank=16, n_layers=3)
    assert core.param_count() == sum((p.numel() for p in core.parameters()))
    assert core.fullrank_equivalent_params() > core.param_count()

def test_core_v101_trace():
    core = StackedChaoticCoreV101(d=32, ctx_dim=32, rank=8, n_layers=2)
    b = torch.randn(2, 32)
    c = torch.randn(2, 32)
    out = core.step(b, c, return_lyap=True, return_trace=True)
    assert out['belief'].shape == (2, 32)
    assert out['lambdas'].shape == (2, 2)
    assert len(out['layers']) == 2

def test_determinism_same_seed():
    a = instantiate_v101(seed=123)['model']
    b = instantiate_v101(seed=123)['model']
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
