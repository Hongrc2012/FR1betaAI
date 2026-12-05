import os
import sys
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import fr1_codec_head as CODEC_HEAD
import fr1_hybrid_codec as HC
import fr1_numeric as NUM
import fr1_probes as PROBES
import fr1_stats as STATS
import fr1_quant as QUANT
from fr1_bpe import BPETokenizer, WORD_END
from fr1_special_tokenizer import Beta1Tokenizer

def test_hybrid_full_range_roundtrip():
    codec = HC.HybridCodec()
    r = HC.full_range_roundtrip(codec)
    assert r['lossless'] and r['mismatches'] == 0
    assert r['tested'] == codec.max_value + 1

def test_hybrid_encode_batch_matches_encode():
    codec = HC.HybridCodec()
    vs = [0, 1, 31, 32, 100, 961, 1023]
    batch = codec.encode_batch(vs)
    for i, v in enumerate(vs):
        assert torch.equal(batch[i], codec.encode(v))
        assert codec.decode_value(batch[i]) == v

def test_hybrid_oracle_decode():
    r = CODEC_HEAD.verify_hybrid_head()
    assert r['passed']
    assert r['decode_matches_official']
    assert r['active_bits'] == 37
    assert r['unused_bits'] == HC.WIDTH - 37

def test_hybrid_loss_shape():
    ys = torch.arange(6) % 64
    logits = torch.randn(6, 64)
    loss = CODEC_HEAD.hybrid_loss_from_sep(logits, ys)
    assert loss.ndim == 0 and torch.isfinite(loss)

def test_codec_head_full_range():
    r = CODEC_HEAD.verify_full_range_roundtrip()
    assert r['lossless'] and r['mismatches'] == 0

def test_unary_binary_codecs():
    u = NUM.UnaryCodec(32)
    assert u.decode(u.encode(7)) == 7
    assert u.decode(u.encode(0)) == 0
    b = NUM.BinaryCodec(6)
    assert b.decode(b.encode(31)) == 31
    assert b.decode(b.encode(0)) == 0
    ub = u.encode_batch([0, 3, 32])
    assert ub.shape == (3, 32)

def test_numeric_reasoner_forward_backward():
    m = NUM.NumericReasoner(belief_dim=32, w_op=8, w_out=16, n_steps=2, rank=8)
    a = torch.randn(4, 8)
    b = torch.randn(4, 8)
    op = torch.zeros(4, 3)
    op[range(4), [0, 1, 2, 0]] = 1.0
    out, ly = m(a, b, op, return_lyap=True)
    assert out.shape == (4, 16)
    assert ly.shape == (2, 4, 32)
    out.mean().backward()
    assert any((p.grad is not None for p in m.parameters()))

def test_numeric_dataset_determinism():
    a = NUM.make_dataset(n_train=32, n_in=8, n_oor=8, seed=3)
    b = NUM.make_dataset(n_train=32, n_in=8, n_oor=8, seed=3)
    assert a == b

def test_synthetic_isotonic():
    r = PROBES.synthetic_isotonic_demo()
    assert 0.0 <= r['naive_decode_acc'] <= 1.0
    assert 0.0 <= r['isotonic_decode_acc'] <= 1.0

def test_wilson_and_z():
    lo, hi, p = STATS.wilson(5, 20)
    assert 0.0 <= lo <= p <= hi <= 1.0
    assert STATS.wilson(0, 0) == (0.0, 0.0, 0.0)
    r = STATS.one_prop_z_vs_p0(10, 100, 0.05)
    assert 'z' in r and 'ci' in r
    r2 = STATS.two_prop_z(5, 20, 10, 20)
    assert 'significant' in r2

def test_quantization_roundtrip():
    t = torch.randn(37) * 2.0
    for mode in ('float32', 'int8', 'q4'):
        q = QUANT.quantize_tensor(t, mode)
        r = QUANT.dequantize_tensor(q)
        assert r.shape == t.shape
        assert QUANT.nbytes(q) > 0
        if mode == 'float32':
            assert torch.allclose(r, t)

def test_quant_report():
    sd = {'w': torch.randn(16, 16)}
    rep = QUANT.quant_report(sd)
    assert set(rep) == {'float32', 'int8', 'q4'}
    assert rep['int8']['bytes'] < rep['float32']['bytes']

def test_bpe_roundtrip():
    tok = BPETokenizer.train(['hello world hello', 'world of tokens'] * 8, vocab_size=60)
    ids = tok.encode('hello world')
    assert ids
    dec = tok.decode(ids)
    assert 'hello' in dec and 'world' in dec
    data = tok.to_dict()
    tok2 = BPETokenizer.load(data)
    assert tok2.encode('hello world') == ids
    assert tok.fingerprint() == tok2.fingerprint()

def test_special_tokenizer_roundtrip():
    tok = Beta1Tokenizer.train(['hello world 123 code', 'test tokenizer'] * 8, vocab_size=80)
    ids = tok.encode('hello 123', add_lang_tags=True)
    assert ids
    dec = tok.decode(ids)
    assert 'hello' in dec
    data = tok.to_dict()
    tok2 = Beta1Tokenizer.load(data)
    assert tok2.encode('hello 123', add_lang_tags=True) == ids
    assert tok.fingerprint() == tok2.fingerprint()
