import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_chaos import GatedChaoticCell, R_EDGE

class UnaryCodec:

    def __init__(self, width: int):
        self.width = int(width)

    def encode(self, v) -> torch.Tensor:
        v = int(max(0, min(self.width, v)))
        t = torch.zeros(self.width)
        t[:v] = 1.0
        return t

    def encode_batch(self, vs, device=None) -> torch.Tensor:
        vs = torch.as_tensor(vs, dtype=torch.long)
        idx = torch.arange(self.width).unsqueeze(0).expand(vs.numel(), -1)
        out = (idx < vs.unsqueeze(1)).float()
        return out.to(device) if device is not None else out

    @staticmethod
    def decode(logits, threshold: float=0.5) -> int:
        p = torch.sigmoid(logits)
        return int((p > threshold).sum().item())

class BinaryCodec:

    def __init__(self, bits: int):
        self.bits = int(bits)

    def encode(self, v) -> torch.Tensor:
        v = int(max(0, v))
        t = torch.zeros(self.bits)
        for i in range(self.bits):
            t[i] = v >> i & 1
        return t

    def encode_batch(self, vs, device=None) -> torch.Tensor:
        vs = torch.as_tensor(vs, dtype=torch.long)
        out = torch.zeros(vs.numel(), self.bits)
        for i in range(self.bits):
            out[:, i] = (vs >> i & 1).float()
        return out.to(device) if device is not None else out

    @staticmethod
    def decode(logits, threshold: float=0.5) -> int:
        p = torch.sigmoid(logits) > threshold
        val = 0
        for i in range(p.shape[-1]):
            val += int(p[..., i].item()) * (1 << i)
        return val

class NumericReasoner(nn.Module):

    def __init__(self, belief_dim: int=512, w_op: int=32, w_out: int=64, n_ops: int=3, n_steps: int=2, rank: int=96, r_base: float=R_EDGE, eta: float=0.1):
        super().__init__()
        self.belief_dim = belief_dim
        self.w_op = w_op
        self.w_out = w_out
        self.n_ops = n_ops
        self.n_steps = n_steps
        self.in_proj = nn.Linear(2 * w_op + n_ops, belief_dim)
        self.core = GatedChaoticCell(belief_dim, belief_dim, rank=rank, r_base=r_base, eta=eta)
        self.out = nn.Linear(belief_dim, w_out)
        self.ordered = False

    def forward(self, a, b, op, ordered=None, return_lyap=False):
        ctx = self.in_proj(torch.cat([a, b, op], dim=-1))
        h = torch.zeros(a.shape[0], self.belief_dim, device=a.device, dtype=a.dtype)
        use_ordered = self.ordered if ordered is None else ordered
        lyaps = []
        for _ in range(self.n_steps):
            if return_lyap:
                h, lyap = self.core.step(h, ctx, return_lyap=True, ordered=use_ordered)
                lyaps.append(lyap)
            else:
                h = self.core.step(h, ctx, ordered=use_ordered)
        logits = self.out(h)
        if return_lyap:
            return (logits, torch.stack(lyaps, dim=0))
        return logits
OPS = ['add', 'sub', 'mul']
OPS_IDX = {o: i for i, o in enumerate(OPS)}

def _sample(rng: random.Random, in_range: bool, out_hi: int=15):
    op = rng.choice(OPS)
    if in_range:
        if op == 'add':
            a, b = (rng.randint(0, 12), rng.randint(0, 12))
            c = a + b
        elif op == 'sub':
            a = rng.randint(0, 12)
            b = rng.randint(0, a)
            c = a - b
        else:
            a, b = (rng.randint(0, 5), rng.randint(0, 5))
            c = a * b
            if c > 24:
                return _sample(rng, in_range, out_hi)
    elif op == 'add':
        a, b = (rng.randint(13, out_hi), rng.randint(13, out_hi))
        c = a + b
    elif op == 'sub':
        a = rng.randint(13, out_hi)
        b = rng.randint(13, a) if a >= 13 else 0
        c = a - b
    else:
        a, b = (rng.randint(0, 5), rng.randint(0, 5))
        c = a * b
    return (op, a, b, c)

def make_dataset(n_train: int=12000, n_in: int=2000, n_oor: int=2000, seed: int=0, out_hi: int=15):
    rng = random.Random(seed)

    def gen(k, in_range):
        return [_sample(rng, in_range, out_hi=out_hi) for _ in range(k)]
    return (gen(n_train, True), gen(n_in, True), gen(n_oor, False))

def make_wide_dataset(n: int=2000, seed: int=7, hi: int=30):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b = (rng.randint(16, hi), rng.randint(16, hi))
        rows.append(('add', a, b, a + b))
    return rows

def train(model: NumericReasoner, codec, rows, epochs: int=8, batch: int=256, lr: float=0.001, device: str='cpu', log_every: int=4, clip: float=1.0):
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_total = sum((p.numel() for p in model.parameters()))
    n_tr = sum((p.numel() for p in model.parameters() if p.requires_grad))
    assert n_tr == n_total, f': {n_tr}/{n_total}'
    A = torch.stack([codec.encode(a) for _, a, _, _ in rows])
    Bv = torch.stack([codec.encode(b) for _, _, b, _ in rows])
    out_codec = type(codec)(model.w_out)
    OP = torch.zeros(len(rows), model.n_ops)
    C = torch.zeros(len(rows), model.w_out)
    for i, (op, a, b, c) in enumerate(rows):
        OP[i, OPS_IDX[op]] = 1.0
        C[i] = out_codec.encode(c)
    n = len(rows)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, nb = (0.0, 0)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            logits = model(A[idx].to(device), Bv[idx].to(device), OP[idx].to(device))
            loss = F.binary_cross_entropy_with_logits(logits, C[idx].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(idx)
            nb += len(idx)
        mean = tot / nb
        history.append(mean)
        if log_every and (ep + 1) % log_every == 0:
            print(f'    epoch {ep + 1:>3}/{epochs}  loss={mean:.4f}')
    return history

@torch.no_grad()
def evaluate(model: NumericReasoner, codec, rows, device: str='cpu'):
    model.to(device)
    model.eval()
    A = torch.stack([codec.encode(a) for _, a, _, _ in rows]).to(device)
    Bv = torch.stack([codec.encode(b) for _, _, b, _ in rows]).to(device)
    OP = torch.zeros(len(rows), model.n_ops)
    T = torch.zeros(len(rows))
    for i, (op, a, b, c) in enumerate(rows):
        OP[i, OPS_IDX[op]] = 1.0
        T[i] = c
    OP = OP.to(device)
    logits = model(A, Bv, OP)
    pred = torch.tensor([codec.decode(l) for l in logits.cpu()])
    err = (pred - T.cpu()).abs()
    return {'n': len(rows), 'exact': float((err == 0).float().mean()), 'mae': float(err.float().mean())}

def compare_unary_vs_binary(rows_train, rows_in, rows_oor, epochs: int=8, device: str='cpu'):
    unary = NumericReasoner(belief_dim=512, w_op=32, w_out=64, n_steps=2, rank=96)
    train(unary, UnaryCodec(32), rows_train, epochs=epochs, device=device, log_every=0)
    binary = NumericReasoner(belief_dim=512, w_op=6, w_out=6, n_steps=2, rank=96)
    train(binary, BinaryCodec(6), rows_train, epochs=epochs, device=device, log_every=0)
    return {'unary': {'in_range': evaluate(unary, UnaryCodec(32), rows_in, device), 'out_of_range': evaluate(unary, UnaryCodec(32), rows_oor, device)}, 'binary': {'in_range': evaluate(binary, BinaryCodec(6), rows_in, device), 'out_of_range': evaluate(binary, BinaryCodec(6), rows_oor, device)}}
