import os
import pytest
import torch
import fr1_omni as O
import fr1_omni_tokenizer as T
from export_omni import omni_read, omni_write, verify_roundtrip
from infer_omni import run
from omni_data import OmniDataset, collate, make_tokenizer, render_image, render_tone
from train_omni import accuracy, evaluate, make_model, train

def _tok(v=160):
    return make_tokenizer(seed=0) if v is None else T.OmniTokenizer.train(['the red circle is green', 'the tone is high'] * 12, vocab_size=v, min_freq=1)

def _model(tok, **kw):
    defaults = dict(d=32, n_heads=4, n_layers=2, d_ff=64, img_size=32, img_patch=8, aud_len=2048)
    defaults.update(kw)
    return make_model(tok, seed=0, **defaults)

def test_tokenizer_specials_and_roundtrip():
    tok = _tok()
    assert T.UNKNOWN_ID in tok.vocab.values()
    assert tok.id_of('<img>') == T.IMG_ID
    s = 'the red circle'
    ids = tok.encode(s, add_bos=True, add_eos=True)
    assert ids[0] == T.BOS_ID and ids[-1] == T.EOS_ID
    assert tok.decode(ids) == s

def test_tokenizer_chat_template():
    tok = _tok()
    ids = tok.chat_template([('system', 'help'), ('user', 'hi')])
    assert T.SYS_ID in ids and T.USER_ID in ids and (ids[-1] == T.ASSIST_ID)

def test_config_and_blueprints():
    cfg = O.omni_config()
    assert cfg['build'] == O.BUILD
    assert cfg['n_heads'] > 0 and cfg['d'] % cfg['n_heads'] == 0
    for name in O.OMNI_BLUEPRINTS:
        bp = O.omni_blueprint(name)
        assert bp['d'] % bp['n_heads'] == 0

def test_vision_patch_shape():
    tok = _tok()
    m = _model(tok)
    img = torch.randn(2, 3, 32, 32)
    out = m.img(img)
    assert out.shape == (2, m.img.n_patch, m.cfg['d'])

def test_audio_patch_shape():
    tok = _tok()
    m = _model(tok)
    aud = torch.randn(2, 2048)
    out = m.aud(aud)
    assert out.shape[0] == 2 and out.shape[2] == m.cfg['d']

def test_forward_text_only():
    tok = _tok()
    m = _model(tok)
    ids = torch.randint(4, tok.vocab_size, (2, 6))
    out = m.forward(ids)
    assert out['logits'].shape[0] == 2
    assert out['logits'].shape[-1] == tok.vocab_size
    assert out['mask'].all()

def test_forward_multimodal_expands_sequence():
    tok = _tok()
    m = _model(tok)
    ids = torch.tensor([[T.BOS_ID, T.IMG_ID, 20, 21, T.EOS_ID], [T.BOS_ID, T.AUD_ID, 22, 23, T.EOS_ID]])
    img = torch.randn(2, 3, 32, 32)
    aud = torch.randn(2, 2048)
    out = m.forward(ids, img, aud)
    plain = m.forward(torch.tensor([[T.BOS_ID, 20, 21, T.EOS_ID]]))
    assert out['logits'].shape[1] > plain['logits'].shape[1]
    assert out['logits'].shape[-1] == tok.vocab_size

def test_attention_is_causal():
    tok = _tok()
    m = _model(tok)
    ids = torch.randint(4, tok.vocab_size, (1, 5))
    a = m.forward(ids)['logits']
    ids2 = ids.clone()
    ids2[0, 2] = (ids2[0, 2] + 7) % tok.vocab_size
    b = m.forward(ids2)['logits']
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-05)
    assert not torch.allclose(a[0, 3], b[0, 3], atol=1e-05)

def test_loss_finite_and_backward():
    tok = _tok()
    m = _model(tok)
    ds = OmniDataset(tok, n=6, seed=0)
    batch = collate([ds[i] for i in range(4)])
    loss = m.loss(batch['ids'], batch['image'], batch['audio'], batch['labels'])
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all((torch.isfinite(g).all() for g in grads))

def test_kv_cache_matches_full_forward():
    tok = _tok()
    m = _model(tok)
    m.eval()
    ids = torch.randint(4, tok.vocab_size, (1, 6))
    with torch.no_grad():
        full = m.forward(ids)['logits'][0, -1]
        step_logits = None
        for t in range(ids.shape[1]):
            step = m.forward(ids[:, t:t + 1], start=t, past=None if t == 0 else past, use_cache=True)
            step_logits = step['logits'][0, -1]
            past = step['past']
        assert torch.allclose(full, step_logits, atol=0.0001)

def test_generate_length_and_eos():
    tok = _tok()
    m = _model(tok)
    out = m.generate([T.BOS_ID, 20, 21], max_new_tokens=6, seed=0)
    assert 0 <= len(out) <= 6
    assert all((0 <= i < tok.vocab_size for i in out))

def test_boundary_and_tool_loop():
    tok = _tok()
    m = _model(tok)
    m.tools.register('calc', lambda: 7)
    ids = torch.tensor([[T.BOS_ID, T.IMG_ID, 20, T.EOS_ID]])
    img = torch.randn(1, 3, 32, 32)
    dec = m.decide(ids, img)
    assert 0.0 <= dec['sufficiency'] <= 1.0
    assert isinstance(dec['refuse'], bool)
    res = m.generate_with_tools([T.BOS_ID, T.IMG_ID, 20], image=img, max_new_tokens=5, seed=0)
    assert 'text' in res and 'trace' in res

def test_checkpoint_roundtrip(tmp_path):
    tok = _tok()
    m = _model(tok)
    p = str(tmp_path / 'm.pt')
    m.save_checkpoint(p, tokenizer=tok)
    m2, info = OmniLLMLoad(p)
    assert m2.param_count() == m.param_count()
    assert m2.tokenizer.vocab_size == tok.vocab_size
    for k in m.state_dict():
        assert torch.equal(m.state_dict()[k], m2.state_dict()[k])

def OmniLLMLoad(p):
    from fr1_omni import OmniLLM
    return OmniLLM.load_checkpoint(p)

def test_omni_export_lossless(tmp_path):
    tok = _tok()
    m = _model(tok)
    p = str(tmp_path / 'm.omni')
    omni_write(p, m, tokenizer=tok)
    assert verify_roundtrip(p, m)['ok'] is True

def test_export_preserves_int64(tmp_path):
    tok = _tok()
    m = _model(tok)
    p = str(tmp_path / 'i.omni')
    omni_write(p, m, tokenizer=tok)
    m2, _ = omni_read(p)
    assert torch.equal(m2.tok.weight, m.tok.weight)

def test_infer_pipeline_runs():
    tok = make_tokenizer(seed=0)
    m = _model(tok)
    res = run(m, 'what is in the image', kind='image', max_new_tokens=5, calc_value=3)
    assert isinstance(res['text'], str)
    assert len(res['trace']) >= 1

def test_training_converges():
    tok = make_tokenizer(seed=0)
    res = train(tokenizer=tok, epochs=12, batch_size=16, n=80, seed=0, verbose=False, d=32, n_heads=4, n_layers=2, d_ff=64, img_size=32, img_patch=8, aud_len=2048)
    assert res['final']['loss'] < res['history'][0]['loss']
    assert res['final']['acc'] > 0.5

def test_evaluate_masked():
    tok = make_tokenizer(seed=0)
    m = _model(tok)
    ev = evaluate(m, tok, n=12, seed=1)
    assert 0.0 <= ev['answer_acc'] <= 1.0
    assert 0.0 <= ev['sufficiency'] <= 1.0

def test_no_comments_or_cjk():
    names = ('fr1_omni.py', 'fr1_omni_tokenizer.py', 'omni_data.py', 'train_omni.py', 'infer_omni.py', 'export_omni.py')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in names:
        src = open(os.path.join(root, name), encoding='utf-8').read()
        assert not any((line.strip().startswith('#') for line in src.splitlines())), name
        assert '"""' not in src and "'''" not in src, name
        assert not any(('一' <= ch <= '鿿' for ch in src)), name
