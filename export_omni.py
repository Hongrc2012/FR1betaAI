import struct
import numpy as np
import torch
DTYPE = {'float32': 0, 'float16': 1, 'int32': 2, 'int64': 3, 'uint8': 4, 'int8': 5, 'bool': 6}
INV_DTYPE = {v: k for k, v in DTYPE.items()}
MAGIC = b'OMNI'
VERSION = 1

def _to_np(t):
    t = t.detach().cpu()
    if t.dtype == torch.bool:
        return (t.numpy().astype(np.uint8), 'bool')
    if t.dtype == torch.float16:
        return (t.numpy().astype(np.float16), 'float16')
    if t.dtype in (torch.int32, torch.long):
        return (t.numpy().astype(np.int64), 'int64')
    return (t.numpy().astype(np.float32), 'float32')

def omni_write(path, model, tokenizer=None, meta=None):
    info = dict(cfg=model.config(), param_count=model.param_count())
    if meta:
        info.update(meta)
    tensors = {}
    for k, v in model.state_dict().items():
        arr, dt = _to_np(v)
        tensors[k] = (dt, arr)
    payload_token = tokenizer.to_dict() if tokenizer is not None else None
    import json
    header = json.dumps(dict(magic=MAGIC.decode(), version=VERSION, info=info, tokenizer=payload_token, tensors={k: dict(dtype=dt, shape=list(a.shape), nbytes=int(a.nbytes)) for k, (dt, a) in tensors.items()}), ensure_ascii=False, sort_keys=True).encode('utf-8')
    with open(path, 'wb') as f:
        f.write(MAGIC)
        f.write(struct.pack('<I', VERSION))
        f.write(struct.pack('<Q', len(header)))
        f.write(header)
        for k in sorted(tensors):
            _, a = tensors[k]
            f.write(a.tobytes(order='C'))
    return path

def omni_read(path, map_location='cpu'):
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError('magic mismatch: ' + repr(magic))
        version = struct.unpack('<I', f.read(4))[0]
        hlen = struct.unpack('<Q', f.read(8))[0]
        import json
        header = json.loads(f.read(hlen).decode('utf-8'))
        state = {}
        for k in sorted(header['tensors']):
            spec = header['tensors'][k]
            dt = spec['dtype']
            shape = tuple(spec['shape'])
            count = int(np.prod(shape)) if shape else 1
            nbytes = count * np.dtype(dt).itemsize
            raw = f.read(nbytes)
            arr = np.frombuffer(raw, dtype=dt).reshape(shape)
            if dt == 'bool':
                t = torch.tensor(arr.astype(bool), dtype=torch.bool)
            elif dt == 'float16':
                t = torch.tensor(arr.astype(np.float16), dtype=torch.float16)
            elif dt == 'int64':
                t = torch.tensor(arr.astype(np.int64), dtype=torch.long)
            else:
                t = torch.tensor(arr.astype(np.float32), dtype=torch.float32)
            state[k] = t
    from fr1_omni import OmniLLM
    from fr1_omni_tokenizer import OmniTokenizer
    tok = None
    if header.get('tokenizer') is not None:
        tok = OmniTokenizer.load(header['tokenizer'])
    model = OmniLLM(header['info']['cfg'], tokenizer=tok)
    model.load_state_dict(state, strict=True)
    return (model, header['info'])

def verify_roundtrip(path, model):
    restored, info = omni_read(path)
    diff = 0.0
    for k, v in model.state_dict().items():
        rv = restored.state_dict()[k].float()
        diff = max(diff, float((rv - v.detach().cpu().float()).abs().max()))
    return dict(max_diff=diff, params=info['param_count'], ok=diff == 0.0)
