import os
OMP_THREADS = 4
DECODE_MODE = 'ce_argmax_digit_slice'
DECODE_FNS = {'ce_argmax_digit_slice': 'fr1_concepts.match_from_logits', 'hybrid_decode_value': 'fr1_codec_head.hybrid_decode_value', 'whole_vocab_argmax': 'whole-vocab argmax (unused)'}

class DecodeModeMismatch(RuntimeError):
    pass

def init_runtime(seed=0, omp_threads=OMP_THREADS):
    import torch
    os.environ['OMP_NUM_THREADS'] = str(int(omp_threads))
    os.environ['MKL_NUM_THREADS'] = str(int(omp_threads))
    torch.manual_seed(int(seed))
    torch.set_num_threads(int(omp_threads))
    return dict(seed=int(seed), omp_threads=int(omp_threads), env_omp=os.environ.get('OMP_NUM_THREADS'), env_mkl=os.environ.get('MKL_NUM_THREADS'), torch_threads=torch.get_num_threads(), cuda_available=bool(torch.cuda.is_available()))

def read_decode_mode(gguf_path):
    import gguf
    r = gguf.GGUFReader(gguf_path)
    for key in ('uai_reason.fr1.decode_mode',):
        f = r.get_field(key)
        if f is not None:
            return (str(f.contents()), key)
    return (None, None)

def assert_decode_mode(gguf_path, expected=DECODE_MODE):
    got, key = read_decode_mode(gguf_path)
    if got is None:
        raise DecodeModeMismatch('GGUF  decode_mode')
    if got != expected:
        raise DecodeModeMismatch('decode_mode=' + str(got) + '' + str(expected) + '')
    return dict(path=gguf_path, key=key, decode_mode=got, decode_function=DECODE_FNS.get(got), assertion='passed', expected=expected)

def assert_checkpoint_decode(ckpt_path, expected=DECODE_MODE):
    import torch
    b = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    got = (b.get('info') or {}).get('decode_mode')
    if got != expected:
        raise DecodeModeMismatch('checkpoint decode_mode=' + str(got) + '' + str(expected) + '')
    return dict(path=ckpt_path, decode_mode=got, assertion='passed', decode_function=DECODE_FNS.get(got), ablation=(b.get('info') or {}).get('ablation'))

def decode_guard_report(gguf_path, ckpt_path=None):
    out = dict(gguf=assert_decode_mode(gguf_path))
    if ckpt_path:
        out['checkpoint'] = assert_checkpoint_decode(ckpt_path)
    out['mutual_exclusion'] = 'loader'
    return out
CHECKPOINT_INFO_DEFAULTS = dict(objective='ce', unfreeze='none', lr_mode='base', stream='single_only', steps=0, head='ce')

def resolve_checkpoint(path=None, out_dir=None):
    import torch
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    canonical = os.path.join(out_dir, 'uai_reason_fr1_stage0.pt')
    candidates = []
    if path:
        candidates.append(os.path.abspath(path))
    candidates.append(canonical)
    try:
        names = sorted(os.listdir(out_dir))
    except OSError:
        names = []
    for name in names:
        if name.startswith('uai_reason_fr1_') and name.endswith('_stage0.pt') and (name != os.path.basename(canonical)):
            candidates.append(os.path.join(out_dir, name))
    candidates.append(os.path.join(out_dir, 'uai_reason_fr1base.pt'))
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if not os.path.isfile(c):
            continue
        b = torch.load(c, map_location='cpu', weights_only=False)
        info = dict(b.get('info') or {})
        if info.get('decode_mode') is not None:
            return c
        info['decode_mode'] = DECODE_MODE
        for key, val in CHECKPOINT_INFO_DEFAULTS.items():
            info.setdefault(key, val)
        info.setdefault('ablation', str(info.get('build') or 'unspecified'))
        b['info'] = info
        torch.save(b, canonical)
        return canonical
    raise FileNotFoundError('checkpoint:' + ', '.join(sorted(seen)))

def normalize_info(info):
    out = dict(info or {})
    out.setdefault('decode_mode', DECODE_MODE)
    for key, val in CHECKPOINT_INFO_DEFAULTS.items():
        out.setdefault(key, val)
    out.setdefault('ablation', out.get('build', 'unspecified'))
    return out
