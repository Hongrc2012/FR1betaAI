import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_chaos import GatedChaoticCell, DynamicsFiLM, CoupledMapLattice, effective_r, R_EDGE
DEFAULT_LM_CONFIG = dict(vocab_size=1024, d_belief=512, embed_rank=64, max_pos=256, chaos_rank=96, r_base=R_EDGE, cml_rank=32, cml_gain=0.1, dialog_steps=1, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15)

class ChaoticLM(nn.Module):

    def __init__(self, vocab_size=1024, d_belief=512, embed_rank=64, max_pos=256, chaos_rank=96, r_base=R_EDGE, cml_rank=32, cml_gain=0.1, dialog_steps=1, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15):
        super().__init__()
        self.V = int(vocab_size)
        self.d = int(d_belief)
        self.k = int(embed_rank)
        self.max_pos = int(max_pos)
        self.dialog_steps = int(dialog_steps)
        self.cml_gain = float(cml_gain)
        self.style_dim = int(style_dim)
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.lam_gain = float(lam_gain)
        self.tok_low = nn.Embedding(self.V, self.k)
        self.tok_up = nn.Linear(self.k, self.d, bias=False)
        self.pos = nn.Embedding(self.max_pos, self.d)
        nn.init.normal_(self.tok_low.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.core = GatedChaoticCell(self.d, self.d, rank=chaos_rank, r_base=r_base)
        self.film = DynamicsFiLM(self.style_dim, self.d)
        self.cml = CoupledMapLattice(self.d, self.d, rank=cml_rank)
        self.ln = nn.LayerNorm(self.d)
        self.out_down = nn.Linear(self.d, self.k, bias=False)
        self.head_bias = nn.Parameter(torch.zeros(self.V))

    def config(self):
        return dict(vocab_size=self.V, d_belief=self.d, embed_rank=self.k, max_pos=self.max_pos, chaos_rank=self.core.k, r_base=self.core.r_base, cml_rank=self.cml.rank, cml_gain=self.cml_gain, dialog_steps=self.dialog_steps, style_dim=self.style_dim, pad_id=self.pad_id, bos_id=self.bos_id, eos_id=self.eos_id, lam_gain=self.lam_gain)

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def gguf_items(self):
        return [(f'uai_reason.lm.{k}', t.detach().cpu().numpy().astype(np.float32)) for k, t in self.state_dict().items()]

    @classmethod
    def from_config(cls, cfg, state=None):
        m = cls(**cfg)
        if state is not None:
            m.load_state_dict(state)
        return m

    def film_from(self, B, style=None, tau=None):
        dtype, device = (self.tok_low.weight.dtype, self.tok_low.weight.device)
        if style is None:
            style = torch.zeros(B, self.style_dim, dtype=dtype, device=device)
        else:
            style = torch.as_tensor(style, dtype=dtype, device=device)
            if style.dim() == 1:
                style = style.unsqueeze(0).expand(B, -1)
        gamma, beta, tau_f = self.film(style)
        if tau is not None:
            tau_f = torch.full_like(tau_f, float(tau))
        return (gamma, beta, tau_f)

    def pos_index(self, start_pos, t):
        p = int(start_pos) + int(t)
        if p < 0 or p >= self.max_pos:
            raise ValueError('absolute position ' + str(p) + ' exceeds max_pos=' + str(self.max_pos))
        return p

    def embed(self, tok, pos):
        return self.tok_up(self.tok_low(tok)) + self.pos(pos)

    def logits_from(self, belief):
        h = self.out_down(self.ln(belief))
        return h @ self.tok_low.weight.T + self.head_bias

    def step_token(self, belief, tok, pos, film, ordered=False, trace=False):
        c = self.embed(tok, pos)
        cml_info = None
        if self.dialog_steps > 0:
            h = self.cml.to_state(belief)
            r_eff = effective_r(self.core.r_param, film[2], ordered=ordered)
            eps = sync = xs = None
            for _ in range(self.dialog_steps):
                h, eps, sync, xs = self.cml.step(h, c, film[2], r=r_eff)
            belief = belief + self.cml_gain * (h - 0.5)
            if trace:
                cml_info = dict(epsilon=float(eps.detach().mean()), sync_error=float(sync.detach().mean()), x=float(xs.detach().mean()))
        belief, lyap = self.core.step(belief, c, film=film, return_lyap=True, ordered=ordered)
        lam = float(lyap.detach().mean())
        return (belief, self.logits_from(belief), lam, cml_info)

    def init_belief(self, B, device=None, dtype=None):
        device = device or self.tok_low.weight.device
        dtype = dtype or self.tok_low.weight.dtype
        return torch.zeros(B, self.d, device=device, dtype=dtype)

    def _positions(self, B, start, T, device):
        if T and (start < 0 or start + T > self.max_pos):
            self.pos_index(start, T - 1)
        return torch.arange(start, start + T, device=device)

    def forward(self, ids, style=None, tau=None, ordered=False, init_belief=None, start_pos=0, return_trace=False):
        B, T = ids.shape
        film = self.film_from(B, style, tau)
        b = self.init_belief(B, ids.device) if init_belief is None else init_belief
        logits, lams, trace = ([], [], [])
        pos_all = self._positions(B, start_pos, T, ids.device)
        for t in range(T):
            pos = pos_all[t].expand(B)
            b, lg, lam, ci = self.step_token(b, ids[:, t], pos, film, ordered, trace=return_trace)
            logits.append(lg)
            lams.append(lam)
            if return_trace:
                trace.append(dict(step=start_pos + t, lambda_=lam, cml=ci))
        if logits:
            logits = torch.stack(logits, dim=1)
            lambdas = torch.tensor(lams, dtype=film[2].dtype, device=ids.device)
        else:
            logits = torch.empty(B, 0, self.V, dtype=film[2].dtype, device=ids.device)
            lambdas = torch.empty(0, dtype=film[2].dtype, device=ids.device)
        out = dict(logits=logits, belief=b, lambdas=lambdas)
        if return_trace:
            out['trace'] = trace
        return out

    def loss_on(self, ids, ordered=False, label_smoothing=0.0):
        logits = self.forward(ids, ordered=ordered)['logits']
        return F.cross_entropy(logits[:, :-1].reshape(-1, self.V).float(), ids[:, 1:].reshape(-1), ignore_index=self.pad_id, label_smoothing=label_smoothing)

    @torch.no_grad()
    def teacher_acc(self, ids, ordered=False):
        logits = self.forward(ids, ordered=ordered)['logits'][:, :-1]
        tgt = ids[:, 1:]
        mask = tgt != self.pad_id
        pred = logits.argmax(-1)
        return float((pred[mask] == tgt[mask]).float().mean())

    @staticmethod
    def _sample(logits, temperature, top_k, top_p, repetition_penalty, seen, generator):
        l = logits.float().clone()
        if repetition_penalty != 1.0 and seen:
            idx = torch.tensor(sorted(set(seen)), dtype=torch.long, device=l.device)
            l[idx] = torch.where(l[idx] > 0, l[idx] / repetition_penalty, l[idx] * repetition_penalty)
        probs = torch.softmax(l / max(float(temperature), 0.001), dim=-1)
        if top_k and top_k > 0:
            k = min(int(top_k), probs.numel())
            vals, _ = torch.topk(probs, k)
            probs[probs < vals[-1]] = 0.0
        if top_p and 0.0 < top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            sp = torch.where(sp.cumsum(-1) - sp > top_p, torch.zeros_like(sp), sp)
            probs = torch.zeros_like(probs).scatter_(-1, si, sp)
        probs = probs / probs.sum() if float(probs.sum()) > 0 else torch.softmax(logits.float(), dim=-1)
        return int(torch.multinomial(probs, 1, generator=generator).item())

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=32, temperature=0.9, top_k=20, top_p=0.95, repetition_penalty=1.15, tau=None, style=None, ordered=False, seed=0, return_trace=False):
        self.eval()
        if not prompt_ids:
            prompt_ids = [self.bos_id]
        prompt_ids = list(prompt_ids)[:self.max_pos]
        device = self.tok_low.weight.device
        ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        film = self.film_from(1, style, tau)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        b = self.init_belief(1, device)
        lam, last_logits, pending_cml = (0.0, None, None)
        for t in range(len(prompt_ids)):
            pos = torch.full((1,), self.pos_index(0, t), dtype=torch.long, device=device)
            b, last_logits, lam, pending_cml = self.step_token(b, ids[:, t], pos, film, ordered, trace=return_trace)
        out = list(prompt_ids)
        trace = []
        budget = min(int(max_new_tokens), self.max_pos - len(prompt_ids))
        for i in range(budget):
            temp_eff = temperature * (1.0 + self.lam_gain * math.tanh(lam))
            nxt = self._sample(last_logits[0], temp_eff, top_k, top_p, repetition_penalty, out, gen)
            out.append(nxt)
            if return_trace:
                trace.append(dict(step=i, token=nxt, lambda_=lam, temperature=temp_eff, tau=tau, cml=pending_cml))
            if nxt == self.eos_id:
                break
            pos = torch.full((1,), self.pos_index(0, len(prompt_ids) + i), dtype=torch.long, device=device)
            tok = torch.tensor([nxt], dtype=torch.long, device=device)
            b, last_logits, lam, pending_cml = self.step_token(b, tok, pos, film, ordered, trace=return_trace)
        res = dict(ids=out, new_tokens=out[len(prompt_ids):], stopped_by_eos=out[-1] == self.eos_id)
        if return_trace:
            res['trace'] = trace
        return res
