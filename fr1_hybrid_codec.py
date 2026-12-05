import hashlib
import json
import torch
UNARY_DIM = 32
BASE = 32
PLACE_BITS = 5
WIDTH = 64
PLACE_OFFSET = UNARY_DIM
MAX_VALUE = (BASE - 1) * BASE + (BASE - 1)

class HybridCodec:

    def __init__(self, width: int=WIDTH):
        assert int(width) == WIDTH, f'FR1  width={WIDTH} unary_dim/base/place_bits'
        self.width = WIDTH
        self.unary_dim = UNARY_DIM
        self.base = BASE
        self.place_bits = PLACE_BITS
        self.place_offset = PLACE_OFFSET
        self.max_value = MAX_VALUE

    def _split(self, v):
        v = int(max(0, min(self.max_value, v)))
        return (v % self.base, v // self.base)

    def encode(self, v) -> torch.Tensor:
        r, q = self._split(v)
        t = torch.zeros(self.width)
        t[:r] = 1.0
        for i in range(self.place_bits):
            if q >> i & 1:
                t[self.place_offset + i] = 1.0
        return t

    def encode_batch(self, vs, device=None) -> torch.Tensor:
        vs = [int(v) for v in vs]
        out = torch.stack([self.encode(v) for v in vs])
        return out.to(device) if device is not None else out

    @staticmethod
    def decode_value(vec, threshold: float=0.5) -> int:
        b = torch.as_tensor(vec).flatten() > threshold
        r = int(b[:UNARY_DIM].sum().item())
        q = 0
        for i in range(PLACE_BITS):
            if bool(b[PLACE_OFFSET + i].item()):
                q |= 1 << i
        return q * BASE + min(r, BASE - 1)

    @classmethod
    def decode(cls, logits, threshold: float=0.5) -> int:
        p = torch.sigmoid(torch.as_tensor(logits).flatten())
        return cls.decode_value(p, threshold=threshold)

    def decode_batch(self, logits, threshold: float=0.5):
        lg = torch.as_tensor(logits)
        if lg.dim() == 1:
            lg = lg.unsqueeze(0)
        return [self.decode(row, threshold) for row in lg]

    def active_mask(self) -> torch.Tensor:
        m = torch.zeros(self.width)
        m[:self.unary_dim] = 1.0
        m[self.place_offset:self.place_offset + self.place_bits] = 1.0
        return m

    def is_pure_unary(self, v) -> bool:
        return int(v) < self.base

    def describe(self, v):
        r, q = self._split(v)
        return dict(v=int(v), r=r, q=q, unary_bits=r, place_binary=format(q, f'0{self.place_bits}b'), reconstruct=q * self.base + r, pure_unary=self.is_pure_unary(v))

    def config(self):
        return dict(codec='hybrid_unary_plus_placevalue', width=self.width, unary_dim=self.unary_dim, base=self.base, place_bits=self.place_bits, place_offset=self.place_offset, max_value=self.max_value, value_range=f'0..{self.max_value}')

    def fingerprint(self):
        blob = json.dumps(self.config(), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()

def pure_unary_width_needed(max_value: int) -> int:
    return int(max_value) + 1

def output_layer_params(d_belief: int, width: int, bias: bool=True) -> int:
    return int(d_belief) * int(width) + (int(width) if bias else 0)

def budget_report(d_belief: int=512, max_value: int=961, total_budgets=(1000000000, 5000000000), bias: bool=False):
    pure_w = pure_unary_width_needed(max_value)
    pure_p = output_layer_params(d_belief, pure_w, bias=bias)
    hybrid_p = output_layer_params(d_belief, WIDTH, bias=bias)
    saved = pure_p - hybrid_p
    budgets = {}
    for b in total_budgets:
        budgets[str(b)] = dict(pure_unary_pct=round(100.0 * pure_p / b, 6), hybrid_pct=round(100.0 * hybrid_p / b, 6))
    return dict(d_belief=d_belief, scene_max_value=max_value, codec_max_value=MAX_VALUE, bias_in_params=bias, pure_unary=dict(width=pure_w, params=pure_p, expression=f'{d_belief}×{pure_w}={pure_p}'), hybrid=dict(width=WIDTH, params=hybrid_p, expression=f'{d_belief}×{WIDTH}={hybrid_p}'), params_saved=saved, width_ratio=round(pure_w / WIDTH, 4), param_ratio=round(pure_p / max(hybrid_p, 1), 4), value_range_pure_unary_64='0..63', value_range_hybrid_64=f'0..{MAX_VALUE}', budgets_true=budgets, honesty_note='492K  1B  49%33K  3% 459K512962=492,544492K51264=32,76833K 459,776459K492K/1B  0.05%33K/1B  0.003%1000 1M  K w_out962  64 459K 0..63  0..1023')

def full_range_roundtrip(codec: HybridCodec=None):
    codec = codec or HybridCodec()
    bad = [v for v in range(codec.max_value + 1) if codec.decode_value(codec.encode(v)) != v]
    return dict(tested=codec.max_value + 1, mismatches=len(bad), first_bad=bad[:8], lossless=len(bad) == 0)
