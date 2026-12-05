import torch
SUPPORTED = ('float32', 'int8', 'q4')

def _f32(t):
    return t.detach().cpu().to(torch.float32)

def quantize_tensor(t, mode):
    if mode not in SUPPORTED:
        raise ValueError(f': {mode} {SUPPORTED}')
    x = _f32(t)
    shape, n = (tuple(x.shape), int(x.numel()))
    if mode == 'float32':
        return dict(payload=x.contiguous(), scale=0.0, shape=shape, n=n, mode=mode)
    if mode == 'int8':
        scale = max(float(x.abs().max()) / 127.0, 1e-08)
        q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
        return dict(payload=q, scale=float(scale), shape=shape, n=n, mode=mode)
    scale = max(float(x.abs().max()) / 7.0, 1e-08)
    q = (torch.round(x / scale).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8).flatten()
    if n % 2:
        q = torch.cat([q, torch.zeros(1, dtype=torch.uint8)])
    lo = q[0::2].long() & 15
    hi = (q[1::2].long() & 15) << 4
    packed = (lo | hi).to(torch.uint8).contiguous()
    return dict(payload=packed, scale=float(scale), shape=shape, n=n, mode=mode)

def dequantize_tensor(item):
    p, s, shape, n, mode = (item['payload'], item['scale'], item['shape'], item['n'], item['mode'])
    if mode == 'float32':
        return p.reshape(shape).clone()
    if mode == 'int8':
        return (p.float() * s).reshape(shape)
    if mode == 'q4':
        pl = p.long()
        lo, hi = (pl & 15, pl >> 4 & 15)
        flat = torch.stack([lo, hi], dim=-1).reshape(-1)[:n]
        return ((flat.float() - 8.0) * s).reshape(shape)
    raise ValueError(mode)

def nbytes(item):
    b = item['payload'].numel() * item['payload'].element_size()
    return b + (0 if item['mode'] == 'float32' else 4)

def quantize_state_dict(sd, mode):
    return {k: quantize_tensor(v, mode) for k, v in sd.items() if torch.is_floating_point(v)}

def dequantize_state_dict(qsd):
    return {k: dequantize_tensor(v) for k, v in qsd.items()}

def quant_report(sd, modes=SUPPORTED):
    out, base = ({}, None)
    total_n = sum((v.numel() for v in sd.values() if torch.is_floating_point(v)))
    for mode in modes:
        qsd = quantize_state_dict(sd, mode)
        size = sum((nbytes(i) for i in qsd.values()))
        if base is None:
            base = size
        max_err = 0.0
        abs_sum = 0.0
        cos_sum = 0.0
        cos_n = 0
        for k, item in qsd.items():
            o = _f32(sd[k]).flatten()
            r = dequantize_tensor(item).flatten()
            e = (o - r).abs()
            max_err = max(max_err, float(e.max()))
            abs_sum += float(e.sum())
            on, rn = (float(o.norm()), float(r.norm()))
            cos_sum += 1.0 if on < 1e-12 or rn < 1e-12 else float(o @ r / (on * rn))
            cos_n += 1
        out[mode] = dict(tensors=len(qsd), params=int(total_n), bytes=int(size), MiB=round(size / 1024 ** 2, 4), bytes_per_param=round(size / max(total_n, 1), 4), max_abs_err=round(max_err, 6), mean_abs_err=round(abs_sum / max(total_n, 1), 6), mean_cosine=round(cos_sum / max(cos_n, 1), 6), compression_vs_f32=round(base / max(size, 1), 3))
    return out

def estimate_8b(param_count=8000000000):
    return dict(param_count=int(param_count), INT8=dict(bytes_per_param=1.0, GB=round(param_count / 1000000000.0, 2), GiB=round(param_count / 1024 ** 3, 2), note='8B1B8GB'), Q4=dict(bytes_per_param=0.5, GB=round(param_count * 0.5 / 1000000000.0, 2), GiB=round(param_count * 0.5 / 1024 ** 3, 2), note=''), caveat='')
