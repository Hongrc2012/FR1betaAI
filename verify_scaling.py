import gc
import json
import os
import torch
from fr1_omni import OmniLLM, omni_blueprint, OMNI_BLUEPRINTS
from fr1_omni_tokenizer import OmniTokenizer, BOS_ID, IMG_ID, AUD_ID

def _probe(name, device='cpu'):
    gc.collect()
    cfg = omni_blueprint(name)
    tok = OmniTokenizer.train(['the shape is red circle', 'the tone is high'], vocab_size=cfg['vocab_size'], min_freq=1)
    m = OmniLLM(cfg, tokenizer=tok).to(device)
    m.eval()
    n_params = m.param_count()
    ids = torch.randint(4, cfg['vocab_size'], (1, 6))
    with torch.no_grad():
        out_full = m.forward(ids, use_cache=False)
        full_logits = out_full['logits']
        past = None
        step_logits = None
        for t in range(ids.shape[1]):
            step = m.forward(ids[:, t:t + 1], start=t, past=None if t == 0 else past, use_cache=True)
            step_logits = step['logits']
            past = step['past']
        logits2 = step_logits
        del past
    fwd_ok = bool(torch.isfinite(full_logits).all())
    cache_ok = bool(torch.isfinite(logits2).all())
    max_diff = None
    try:
        max_diff = float((full_logits[0, -1] - logits2[0, -1]).abs().max())
    except Exception:
        pass
    hwm = None
    if device == 'cpu':
        try:
            import resource
            hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            pass
    del m, out_full, full_logits, logits2
    gc.collect()
    return dict(name=name, params=n_params, layers=cfg['n_layers'], d=cfg['d'], vocab=cfg['vocab_size'], max_seq=cfg['max_seq'], fwd_ok=fwd_ok, cache_ok=cache_ok, max_diff=max_diff, hwm_mb=hwm)

def main():
    results = []
    for name in ('P0_micro', 'P1_base', 'P2_large'):
        try:
            r = _probe(name)
        except Exception as exc:
            r = dict(name=name, error=type(exc).__name__ + ': ' + str(exc)[:120])
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    out = dict(scope='zero-training structural probe', trained=False, honesty='三档仅做零训练态真实例化与前向量化验证；未执行大规模训练，未声称任何规模能力', results=results)
    with open('scaling_probe.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('[OK] -> scaling_probe.json', flush=True)
if __name__ == '__main__':
    main()
