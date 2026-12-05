import math
import torch
import torch.nn as nn
from fr1_chaos import chaotic_decay
STREAM_NAMES = ('semantic', 'pragmatic', 'knowledge', 'style')
TIER_NAMES = ('short', 'mid', 'long')
DEFAULT_TIERS = ((8, 4), (64, 32), (256, 128))

def _default_task_prior(n_task, n_streams):
    table = torch.tensor([[0.6, 0.1, 0.2, 0.1], [0.1, 0.2, 0.1, 0.6], [0.1, 0.1, 0.7, 0.1]])
    out = torch.zeros(int(n_task), int(n_streams))
    r, c = (min(table.shape[0], out.shape[0]), min(table.shape[1], out.shape[1]))
    out[:r, :c] = table[:r, :c]
    return out

class MultiStreamBelief(nn.Module):

    def __init__(self, d=512, n_streams=4, rank=64, n_task=3):
        super().__init__()
        self.d = int(d)
        self.S = int(n_streams)
        self.k = int(rank)
        self.n_task = int(n_task)
        self.init = nn.Parameter(torch.randn(self.S, self.d) * 0.01)
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(self.d, self.k, bias=False), nn.Linear(self.k, self.d, bias=False)) for _ in range(self.S)])
        self.gate = nn.Linear(self.d + 2 + self.n_task, self.S, bias=True)
        self.register_buffer('task_prior', _default_task_prior(self.n_task, self.S))
        self.out = nn.Sequential(nn.Linear(self.d, self.k, bias=False), nn.Linear(self.k, self.d, bias=False))
        self.ln = nn.LayerNorm(self.d)

    def config(self):
        return dict(d=self.d, n_streams=self.S, rank=self.k, stream_names=list(STREAM_NAMES[:self.S]), n_task=self.n_task)

    def init_state(self, B, device=None, dtype=None):
        device = device or self.init.device
        dtype = dtype or self.init.dtype
        return self.init.unsqueeze(0).expand(B, -1, -1).clone()

    @staticmethod
    def _scalar(v, B, device, dtype):
        if torch.is_tensor(v):
            t = v.to(dtype=dtype, device=device)
            if t.dim() == 0:
                return t.reshape(1, 1).expand(B, 1)
            if t.dim() == 1:
                return t.unsqueeze(-1)
            return t.mean(dim=-1, keepdim=True)
        return torch.full((B, 1), float(v), dtype=dtype, device=device)

    def fuse(self, streams, task=0, phase=0.0, confidence=0.5, task_vec=None):
        B, S, d = streams.shape
        assert S == self.S and d == self.d
        mean = streams.mean(dim=1)
        ph = self._scalar(phase, B, streams.device, streams.dtype)
        cf = self._scalar(confidence, B, streams.device, streams.dtype)
        if task_vec is None:
            tv = torch.zeros(B, self.n_task, dtype=streams.dtype, device=streams.device)
            if isinstance(task, int) and 0 <= task < self.n_task:
                tv[:, task] = 1.0
        else:
            tv = task_vec.to(dtype=streams.dtype, device=streams.device)
        logits = self.gate(torch.cat([mean, ph, cf, tv], dim=-1))
        w = torch.softmax(logits + tv @ self.task_prior, dim=-1)
        parts = torch.stack([self.proj[i](streams[:, i]) for i in range(self.S)], dim=1)
        fused = (w.unsqueeze(-1) * parts).sum(dim=1)
        return (self.ln(self.out(fused)), w)

    def scatter(self, streams, fused_before, fused_after, w):
        delta = (fused_after - fused_before).unsqueeze(1)
        updated = streams + w.unsqueeze(-1) * delta
        rms = updated.pow(2).mean(dim=-1, keepdim=True).sqrt()
        scale = rms.clamp(min=1.0)
        return updated / scale

class TieredMemory(nn.Module):

    def __init__(self, d=512, tiers=DEFAULT_TIERS):
        super().__init__()
        self.d = int(d)
        self.tiers = tuple(((int(c), float(h)) for c, h in tiers))
        self.caps = [c for c, _ in self.tiers]
        self.half_lives = [h for _, h in self.tiers]
        self.total = sum(self.caps)
        offsets, acc = ([], 0)
        for c in self.caps:
            offsets.append(acc)
            acc += c
        self.offsets = offsets
        self.bank = nn.Parameter(torch.zeros(self.total, self.d))
        self.write_proj = nn.Linear(self.d, self.d, bias=False)
        self.read_proj = nn.Linear(self.d, self.d, bias=False)
        self.importance = nn.Linear(self.d, 1, bias=True)
        dec = torch.cat([torch.full((c,), 0.5 ** (1.0 / h)) for c, h in self.tiers])
        self.register_buffer('slot_decay', dec)
        self.register_buffer('tier_offset', torch.tensor(offsets, dtype=torch.long))

    def config(self):
        return dict(d=self.d, tiers=[dict(name=TIER_NAMES[i] if i < 3 else f't{i}', capacity=self.caps[i], half_life=self.half_lives[i]) for i in range(len(self.caps))], mem_slots_total=self.total, mem_slots_long=self.caps[-1], params=sum((p.numel() for p in self.parameters())))

    def init_state(self, B, device=None, dtype=None):
        device = device or self.bank.device
        dtype = dtype or self.bank.dtype
        mem = self.bank.unsqueeze(0).expand(B, -1, -1).clone()
        strength = torch.zeros(B, self.total, dtype=dtype, device=device)
        pointers = [0 for _ in self.caps]
        return (mem, strength, pointers)

    def write(self, belief, mem, strength, pointers, lyap=None):
        strength = chaotic_decay(strength, self.slot_decay, lyap=lyap)
        val = self.write_proj(belief)
        imp = torch.sigmoid(self.importance(belief)).squeeze(-1)
        mem = mem.clone()
        strength = strength.clone()
        for ti, (cap, off) in enumerate(zip(self.caps, self.offsets)):
            idx = off + int(pointers[ti]) % cap
            mem[:, idx, :] = val
            strength[:, idx] = imp
            pointers[ti] = int(pointers[ti]) + 1
        return (mem, strength, pointers)

    def read(self, query, mem, strength):
        projected = self.read_proj(mem)
        scores = torch.einsum('bd,bsd->bs', query, projected) / math.sqrt(self.d)
        w = torch.softmax(scores + torch.log(strength.clamp(min=0.0001)), dim=-1)
        return (torch.einsum('bs,bsd->bd', w, mem), w)

    def tier_strength(self, strength):
        return {TIER_NAMES[i] if i < 3 else f't{i}': float(strength[:, off:off + cap].mean()) for i, (cap, off) in enumerate(zip(self.caps, self.offsets))}
