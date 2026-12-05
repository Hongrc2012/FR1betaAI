import argparse
import json
import os
import struct
import torch
from fr1_mm import MultimodalReasoner, build
MAGIC = b'MMPK'
VERSION = 3
DT_F32 = 0
DT_I64 = 1

def gguf_write(path, model, cfg, meta=None):
    items = []
    for key, tensor in model.state_dict().items():
        arr = tensor.detach().cpu().numpy()
        dtype = DT_F32 if arr.dtype != 'int64' else DT_I64
        body = arr.astype('int64' if dtype == DT_I64 else 'float32').tobytes()
        items.append((key, arr, dtype, body))
    with open(path, 'wb') as f:
        f.write(MAGIC)
        f.write(struct.pack('<I', VERSION))
        f.write(struct.pack('<I', len(items)))
        for key, arr, dtype, body in items:
            kb = key.encode('utf-8')
            f.write(struct.pack('<I', len(kb)))
            f.write(kb)
            f.write(struct.pack('<I', dtype))
            f.write(struct.pack('<I', arr.ndim))
            for d in arr.shape:
                f.write(struct.pack('<I', int(d)))
            f.write(struct.pack('<Q', len(body)))
            f.write(body)
        payload = dict(cfg=cfg, meta=meta or {})
        raw = json.dumps(payload, ensure_ascii=True).encode('utf-8')
        f.write(struct.pack('<I', len(raw)))
        f.write(raw)
    return dict(path=path, tensors=len(items), bytes=os.path.getsize(path))

def gguf_read(path, map_location='cpu'):
    with open(path, 'rb') as f:
        assert f.read(4) == MAGIC
        version = struct.unpack('<I', f.read(4))[0]
        count = struct.unpack('<I', f.read(4))[0]
        state = {}
        for _ in range(count):
            klen = struct.unpack('<I', f.read(4))[0]
            key = f.read(klen).decode('utf-8')
            dtype = struct.unpack('<I', f.read(4))[0]
            ndim = struct.unpack('<I', f.read(4))[0]
            shape = tuple((struct.unpack('<I', f.read(4))[0] for _ in range(ndim)))
            nbytes = struct.unpack('<Q', f.read(8))[0]
            raw = f.read(nbytes)
            if dtype == DT_I64:
                tdtype = torch.int64
            elif dtype == DT_F32:
                tdtype = torch.float32
            else:
                raise ValueError('unknown dtype tag: ' + str(dtype))
            arr = torch.frombuffer(bytearray(raw), dtype=tdtype).reshape(shape).clone()
            state[key] = arr
        mlen = struct.unpack('<I', f.read(4))[0]
        payload = json.loads(f.read(mlen).decode('utf-8'))
    model = MultimodalReasoner.from_config(payload['cfg'], state=state)
    return (model.to(map_location), payload)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--out', default='mm_trained.gguf')
    args = ap.parse_args()
    if args.ckpt:
        model, info = MultimodalReasoner.load_checkpoint(args.ckpt)
        cfg = info['cfg']
    else:
        model, cfg = build(seed=0)
    rec = gguf_write(args.out, model, cfg)
    restored, payload = gguf_read(args.out)
    diffs = []
    for k in model.state_dict():
        a = model.state_dict()[k].float()
        b = restored.state_dict()[k].float()
        diffs.append((a - b).abs().max().item())
    rec['roundtrip_max_diff'] = max(diffs)
    print(json.dumps(rec, ensure_ascii=True))
if __name__ == '__main__':
    main()
