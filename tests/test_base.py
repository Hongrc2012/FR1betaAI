import os
import numpy as np
import pytest
import torch
import fr1_base as B
from fr1_basecore import Beta1LMV101, instantiate_v101
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, 'uai_reason_fr1base.pt')

def _payload():
    return torch.load(CKPT, map_location='cpu', weights_only=False)

def _reference():
    payload = _payload()
    ref = Beta1LMV101.from_config(payload['info']['cfg'])
    ref.load_state_dict(payload['state'], strict=True)
    ref.eval()
    return ref

def test_default_config_matches_checkpoint_cfg():
    cfg = B.default_config()
    g = _payload()['info']['cfg']
    for key in g:
        if key == 'tau_schedule':
            assert list(cfg[key]) == list(g[key])
        else:
            assert cfg[key] == g[key], key

def test_default_config_overrides_extensible():
    cfg = B.default_config(max_pos=256, vocab_size=50000, d_belief=512, n_layers=6)
    assert cfg['max_pos'] == 256
    assert cfg['vocab_size'] == 50000
    assert cfg['d_belief'] == 512
    assert len(cfg['tau_schedule']) == 6

def test_load_checkpoint_strict():
    assert os.path.exists(CKPT)
    model, info = B.load_checkpoint(CKPT)
    assert isinstance(model, Beta1LMV101)
    assert list(model.state_dict().keys()) == list(_payload()['state'].keys())
    assert model.param_count() == 1932432
    assert info['cfg']['max_pos'] == 64

def test_base_adds_no_parameters():
    model, _ = B.build(seed=0)
    ref = instantiate_v101(seed=0)['model']
    assert model.param_count() == ref.param_count()
    assert set(model.state_dict().keys()) == set(ref.state_dict().keys())

def test_numerics_bit_identical():
    ref = _reference()
    model, _ = B.load_checkpoint(CKPT)
    model.eval()
    torch.manual_seed(7)
    ids = torch.randint(0, 120, (3, 12))
    with torch.no_grad():
        a = ref.forward(ids, ordered=True)
        ah, _ = ref.forward_hidden(ids, ordered=True)
        b = model.forward(ids, ordered=True)
        bh, _ = model.forward_hidden(ids, ordered=True)
        gen_a = ref.generate([2, 10, 100], max_new_tokens=10, seed=3)['ids']
        gen_b = model.generate([2, 10, 100], max_new_tokens=10, seed=3)['ids']
    assert torch.equal(a['logits'], b['logits'])
    assert torch.equal(a['lambdas'], b['lambdas'])
    assert torch.equal(ah, bh)
    assert gen_a == gen_b

def test_loss_perplexity_consistency():
    ref = _reference()
    model, _ = B.load_checkpoint(CKPT)
    model.eval()
    torch.manual_seed(7)
    ids = torch.randint(0, 120, (3, 12))
    loss = model.loss_on(ids, ordered=True).item()
    ppl = model.perplexity(ids, ordered=True).item()
    ref_loss = ref.loss_on(ids, ordered=True).item()
    assert abs(loss - ref_loss) < 1e-06
    assert abs(ppl - np.exp(loss)) < 0.001

def test_perplexity_is_finite_positive():
    model, _ = B.build(seed=1)
    model.eval()
    ids = torch.randint(0, 120, (4, 16))
    ppl = model.perplexity(ids)
    assert torch.isfinite(ppl)
    assert ppl.item() > 0

def test_evaluate_api():
    model, _ = B.build(seed=2)
    r = B.evaluate(model, torch.randint(0, 120, (4, 16)))
    assert set(r) == {'loss', 'ppl', 'acc'}
    assert np.isfinite(r['loss']) and np.isfinite(r['ppl'])
    assert 0.0 <= r['acc'] <= 1.0

def test_save_load_roundtrip(tmp_path):
    model, cfg = B.build(seed=3, max_pos=32, vocab_size=200, d_belief=128, embed_rank=64, chaos_rank=32, n_layers=2, inter_rank=32, stream_rank=32, cml_rank=16)
    path = str(tmp_path / 'nested' / 'ckpt.pt')
    model.save_checkpoint(path, meta={'note': 'roundtrip'})
    loaded, info = B.load_checkpoint(path, device='cpu')
    assert loaded.param_count() == model.param_count()
    assert info['build'] == B.BASE_BUILD
    assert info['note'] == 'roundtrip'
    assert info['cfg']['max_pos'] == 32
    for k in model.state_dict():
        assert torch.equal(model.state_dict()[k], loaded.state_dict()[k]), k

def test_saved_checkpoint_loads_via_parent_class(tmp_path):
    model, _ = B.build(seed=4)
    path = str(tmp_path / 'parent.pt')
    model.save_checkpoint(path)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    ref = Beta1LMV101.from_config(payload['info']['cfg'])
    result = ref.load_state_dict(payload['state'], strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []

def test_train_step_reduces_loss():
    model, _ = B.build(seed=5, max_pos=32)
    optimizer = B.make_optimizer(model, lr=0.005)
    torch.manual_seed(9)
    ids = torch.randint(10, 74, (8, 10))
    before = B.evaluate(model, ids)['loss']
    for _ in range(12):
        rec = B.train_step(model, ids, optimizer, grad_clip=1.0)
    after = B.evaluate(model, ids)['loss']
    assert set(rec) == {'loss', 'ppl', 'grad_norm'}
    assert after < before

def test_empty_sequence_forward_safe():
    model, _ = B.build(seed=6)
    out = model.forward(torch.zeros(2, 0, dtype=torch.long))
    assert out['logits'].shape == (2, 0, model.V)
    hidden, _ = model.forward_hidden(torch.zeros(2, 0, dtype=torch.long))
    assert hidden.shape == (2, 0, model.d)

def test_generate_position_limit_safe():
    model, _ = B.build(seed=7, max_pos=24)
    result = model.generate([2] * 30, max_new_tokens=10)
    assert len(result['ids']) <= 24

def test_determinism_same_seed():
    a, _ = B.build(seed=11)
    b, _ = B.build(seed=11)
    ids = torch.randint(0, 120, (2, 8))
    with torch.no_grad():
        assert torch.equal(a.forward(ids)['logits'], b.forward(ids)['logits'])

def test_source_has_no_comments_or_cjk():
    src = open(os.path.join(ROOT, 'fr1_base.py'), encoding='utf-8').read()
    assert not any((line.strip().startswith('#') for line in src.splitlines()))
    assert '"""' not in src and "'''" not in src
    assert not any(('一' <= ch <= '鿿' for ch in src))

def test_build_override_seed_reproducible():
    a, ca = B.build(seed=8, max_pos=40)
    b, cb = B.build(cfg=ca, seed=99)
    assert ca['max_pos'] == cb['max_pos'] == 40
    assert a.param_count() == b.param_count()
