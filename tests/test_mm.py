import os
import pytest
import torch
import fr1_mm as M
from export_mm import gguf_read, gguf_write
from train_mm import batch_loss, evaluate, make_batch, make_vocab, train

def _model(**overrides):
    m, cfg = M.build(seed=0, **overrides)
    return (m, cfg)

def _inputs(cfg, text=True, image=True, audio=False, batch=2):
    kw = {}
    if text:
        kw['text'] = torch.randint(0, cfg['vocab_size'], (batch, 5))
    if image:
        kw['image'] = torch.randn(batch, 4, cfg['img_dim'])
    if audio:
        kw['audio'] = torch.randn(batch, 3, cfg['aud_dim'])
    return kw

def test_config_defaults():
    cfg = M.mm_config()
    assert cfg['build'] == M.BUILD
    assert cfg['d'] > 0 and cfg['n_layers'] >= 1
    assert len(cfg['tau_schedule']) == cfg['n_layers']

def test_config_scale_and_overrides():
    cfg = M.mm_config(scale=2, d=192, n_layers=5, img_dim=96)
    assert cfg['d'] == 192 and cfg['n_layers'] == 5
    assert cfg['img_dim'] == 96

def test_param_count_reasonable():
    m, _ = _model()
    assert 100000 < m.param_count() < 2000000

def test_text_only_forward():
    m, cfg = _model()
    out = m.forward(**_inputs(cfg, text=True, image=False))
    assert out['answer'].shape[0] == 2
    assert torch.isfinite(out['answer']).all()

def test_image_only_forward():
    m, cfg = _model()
    out = m.forward(**_inputs(cfg, text=False, image=True))
    assert out['answer'].shape[0] == 2

def test_audio_only_forward():
    m, cfg = _model()
    out = m.forward(**_inputs(cfg, text=False, image=False, audio=True))
    assert out['answer'].shape[0] == 2

def test_trimodal_forward():
    m, cfg = _model()
    out = m.forward(**_inputs(cfg, text=True, image=True, audio=True))
    for key in ('answer', 'gate', 'sufficiency', 'tone', 'entity', 'understand', 'relay', 'retrieved', 'analog'):
        assert key in out

def test_forward_backward_all_params():
    m, cfg = _model()
    inputs = _inputs(cfg, audio=True)
    inputs['entity'] = torch.randn(2, 6)
    out = m.forward(**inputs)
    loss = sum((v.mean() for k, v in out.items() if k in ('answer', 'gate', 'sufficiency', 'tone', 'understand', 'relay', 'entity', 'agent_tool', 'agent_query'))) + out['retrieved'].mean() + out['analog'].mean()
    loss.backward()
    out2 = m.forward(**_inputs(cfg, audio=True))
    loss2 = out2['answer'].mean() + out2['sufficiency'].mean()
    loss2.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all((g is not None and torch.isfinite(g).all() for g in grads))

def test_query_conditioning_changes_attention():
    m, cfg = _model()
    a = _inputs(cfg, text=True, image=True)
    b = dict(a)
    b['text'] = torch.randint(0, cfg['vocab_size'], b['text'].shape)
    with torch.no_grad():
        wa = m.forward(**a)['att_w']
        wb = m.forward(**b)['att_w']
    assert not torch.allclose(wa, wb)

def test_fast_mode():
    m, cfg = _model()
    out = m.reason(**_inputs(cfg), mode='fast')
    assert out['mode'] == 'fast'
    assert out['n_loops'] == 0
    assert out['final_decision'] == 'fast'

def test_deep_mode_returns_loops():
    m, cfg = _model()
    out = m.reason(**_inputs(cfg), mode='deep')
    assert out['mode'] == 'deep'
    assert 1 <= out['n_loops'] <= cfg['max_loops']
    assert out['final_decision'] in M.DECISIONS
    assert all(('decision' in loop for loop in out['loops']))

def test_invalid_mode_raises():
    m, cfg = _model()
    with pytest.raises(ValueError):
        m.reason(**_inputs(cfg), mode='invalid')

def test_empty_input_raises():
    m, _ = _model()
    with pytest.raises(ValueError):
        m.forward()

def test_agent_call_structure():
    m, cfg = _model()
    out = m.reason(**_inputs(cfg), mode='deep')
    if out['agent_call'] is not None:
        call = out['agent_call']
        assert set(call) == {'tool', 'trigger', 'boundary', 'gate', 'query'}
        assert call['tool'] in M.TOOLS

def test_registry_pluggable():
    m, _ = _model()
    r = m.registry
    r.register_modality('thermal', lambda x: x)
    r.register_knowledge('kb', lambda q: q)
    r.register_tool('notify', lambda x: x)
    r.register_strategy('s1', lambda x: x)
    assert set(r.modalities) == {'thermal'}
    assert set(r.knowledge) == {'kb'}
    assert set(r.tools) == {'notify'}
    assert set(r.strategies) == {'s1'}

def test_style_fiLM_changes_output():
    m, cfg = _model()
    inputs = _inputs(cfg, batch=1)
    with torch.no_grad():
        a = m.forward(**inputs, style=[1, 1, 0, 0, 0, 0, 0, 0])
        b = m.forward(**inputs, style=[0, 0, 1, 1, 1, 1, 1, 1])
    assert not torch.allclose(a['tone'], b['tone'])

def test_checkpoint_roundtrip(tmp_path):
    m, _ = _model()
    path = str(tmp_path / 'm.pt')
    m.save_checkpoint(path, meta={'tag': 'x'})
    loaded, info = M.MultimodalReasoner.load_checkpoint(path)
    assert info['tag'] == 'x'
    assert loaded.param_count() == m.param_count()
    for k in m.state_dict():
        assert torch.equal(m.state_dict()[k], loaded.state_dict()[k])

def test_gguf_lossless_roundtrip(tmp_path):
    m, cfg = _model()
    path = str(tmp_path / 'm.gguf')
    gguf_write(path, m, cfg, meta={'a': 1})
    restored, payload = gguf_read(path)
    assert payload['meta'] == {'a': 1}
    for k in m.state_dict():
        assert torch.equal(m.state_dict()[k], restored.state_dict()[k]), k

def test_knowledge_boundary_training(tmp_path):
    codes, values = make_vocab(12, seed=0)
    model, cfg, result = train(epochs=40, seed=0, verbose=False)
    final = result['final']
    assert final['answer_acc'] >= 0.8
    assert final['gate_acc'] >= 0.9
    assert final['suff_seen'] > final['suff_missing']
    assert final['missing_decision'] == 'missing_kb'
    assert final['missing_agent']['trigger'] is True

def test_batch_loss_finite():
    codes, values = make_vocab(12, seed=0)
    m, _ = _model()
    batch = make_batch(codes, values, 12, batch=8, seed=1)
    loss = batch_loss(m, batch)
    assert torch.isfinite(loss)
    loss.backward()

def test_no_comments_or_cjk():
    names = ('fr1_mm.py', 'train_mm.py', 'infer_mm.py', 'export_mm.py')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in names:
        src = open(os.path.join(root, name), encoding='utf-8').read()
        assert not any((line.strip().startswith('#') for line in src.splitlines())), name
        assert '"""' not in src and "'''" not in src, name
        assert not any(('一' <= ch <= '鿿' for ch in src)), name
