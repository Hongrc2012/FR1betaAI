import argparse
import json
import os
import numpy as np
import torch
from fr1_spec import SEED
from fr1_experiment import EXPERIMENT, OUT_DIR
from fr1_scale import instantiate
from fr1_quant import quantize_state_dict, dequantize_state_dict, nbytes
from fr1_runtime import DECODE_MODE, DECODE_FNS, decode_guard_report
from fr1_runtime_base import init_runtime, DECODE_MODE as DECODE_MODE_BASE, resolve_checkpoint, normalize_info
GGUF_NS = 'uai_reason.fr1.lm'
NS = 'uai_reason.fr1'
STAGE0 = os.path.join(OUT_DIR, 'uai_reason_fr1_stage0.pt')
OUT = os.path.join(OUT_DIR, 'uai_reason_fr1.gguf')
HEAD = 'ce'

def load_model(path=STAGE0):
    resolved = resolve_checkpoint(path)
    b = torch.load(resolved, map_location='cpu', weights_only=False)
    m = instantiate('mechanism', seed=SEED)['model']
    m.load_state_dict(b['state'])
    m.eval()
    return (m, normalize_info(b.get('info')))

def verify_roundtrip(sd, tensors, prefix=GGUF_NS):
    max_err = 0.0
    checked = 0
    missing = []
    shape_mismatch = []
    for key, t in sd.items():
        name = prefix + '.' + key
        g = tensors.get(name)
        if g is None:
            missing.append(name)
            continue
        if tuple(g.shape) != tuple(t.shape):
            shape_mismatch.append(dict(name=name, expected=list(t.shape), got=list(g.shape)))
            continue
        o = t.detach().cpu().numpy().astype(np.float32)
        max_err = max(max_err, float(np.abs(o - np.asarray(g)).max()))
        checked += 1
    lossless = not missing and (not shape_mismatch) and (checked == len(sd)) and (max_err < 1e-05)
    return dict(tensors=checked, expected=len(sd), max_err=max_err, missing=missing, shape_mismatch=shape_mismatch, lossless=lossless, decode_mode=DECODE_MODE)

def export_gguf(out_path=None):
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError('export_gguf  gguf') from exc
    model, info = load_model()
    info = normalize_info(info)
    out_path = out_path or OUT
    w = gguf.GGUFWriter(out_path, 'uai_reason_fr1')
    w.add_name('UAI-REASON FR1')
    w.add_description('FR1: non-Transformer, no attention, no KV cache, low-rank O(d*k) chaotic core. float32 weights, ce_argmax_digit_slice decode.')
    w.add_uint32(f'{NS}.version', 1)
    w.add_string(f'{NS}.build', 'FR1beta107')
    w.add_uint32(f'{NS}.seed', SEED)
    w.add_uint32(f'{NS}.param_count', int(model.param_count()))
    w.add_uint32(f'{NS}.vocab_size', int(model.V))
    w.add_uint32(f'{NS}.d_belief', int(model.d))
    w.add_uint32(f'{NS}.embed_rank', int(model.k))
    w.add_uint32(f'{NS}.n_blocks', int(model.core.L))
    w.add_uint32(f'{NS}.chaos_rank', int(model.core.k))
    w.add_string(f'{NS}.decode_mode', DECODE_MODE)
    w.add_string(f'{NS}.head', HEAD)
    w.add_string(f'{NS}.decode_function', DECODE_FNS[DECODE_MODE])
    w.add_string(f'{NS}.objective', info['objective'])
    w.add_string(f'{NS}.unfreeze', info['unfreeze'])
    w.add_string(f'{NS}.lr_mode', info['lr_mode'])
    w.add_string(f'{NS}.stream', info['stream'])
    w.add_uint32(f'{NS}.steps', int(info['steps']))
    w.add_string(f'{NS}.cfg_json', json.dumps(model.config(), ensure_ascii=False, sort_keys=True, separators=(',', ':')))
    w.add_bool(f'{NS}.transformer', False)
    w.add_bool(f'{NS}.attention', False)
    w.add_bool(f'{NS}.kv_cache', False)
    w.add_bool(f'{NS}.lowrank_core', True)
    sd = model.state_dict()
    for key, t in sd.items():
        w.add_tensor(f'{GGUF_NS}.{key}', t.detach().cpu().numpy().astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    reader = gguf.GGUFReader(out_path)
    nt = {t.name: np.asarray(t.data) for t in reader.tensors}
    report = verify_roundtrip(sd, nt)
    print('[OK] GGUF params=' + str(model.param_count()) + ' -> ' + out_path)
    print('[OK] float32 round-trip: ' + str(report['tensors']) + ' tensors, max|Δ|=' + format(report['max_err'], '.2e'))
    return (out_path, report)

def export_ptq(mode='int8', out_path=None):
    model, info = load_model()
    sd = model.state_dict()
    qsd = quantize_state_dict(sd, mode)
    out_path = out_path or os.path.join(OUT_DIR, 'uai_reason_fr1_' + mode + '.ptq')
    header = dict(build='FR1beta107', mode=mode, param_count=int(model.param_count()), cfg=model.config(), decode_mode=DECODE_MODE, head=HEAD, bytes=sum((nbytes(v) for v in qsd.values())))
    torch.save(dict(mode=mode, header=header, state=qsd), out_path)
    print('[OK] PTQ ' + mode + ': ' + str(len(qsd)) + ' tensors -> ' + out_path)
    return out_path

def verify_ptq(path):
    b = torch.load(path, map_location='cpu', weights_only=False)
    restored = dequantize_state_dict(b['state'])
    ok = all((restored[k].shape == tuple(b['state'][k]['shape']) for k in restored))
    return dict(mode=b['mode'], tensors=len(restored), shapes_ok=ok, decode_mode=b['header'].get('decode_mode'))

def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    init_runtime(SEED, EXPERIMENT['omp_threads'])
    assert DECODE_MODE == DECODE_MODE_BASE
    print('=== FR1  ===')
    r = export_gguf()
    guards = decode_guard_report(r[0], resolve_checkpoint(STAGE0))
    p1 = export_ptq('int8')
    p2 = export_ptq('q4')
    print('PTQ  int8:' + json.dumps(verify_ptq(p1), ensure_ascii=False))
    print('PTQ  q4:' + json.dumps(verify_ptq(p2), ensure_ascii=False))
    assert r[1]['lossless'], 'GGUF float32'
    assert guards['gguf']['assertion'] == 'passed'
    assert guards['checkpoint']['assertion'] == 'passed'
    print('[OK] decode_mode  + float32')
if __name__ == '__main__':
    main()
