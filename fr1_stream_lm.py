import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_chaos import DynamicsFiLM, CoupledMapLattice, R_EDGE
from fr1_chaos_core import StackedChaoticCore, DEFAULT_TAU_SCHEDULE
from fr1_belief import MultiStreamBelief
from fr1_chaotic_lm import ChaoticLM as _BaseLM
DEFAULT_BETA1_LM_CONFIG = dict(vocab_size=2048, d_belief=512, embed_rank=64, max_pos=512, chaos_rank=96, n_layers=3, tau_schedule=list(DEFAULT_TAU_SCHEDULE), inter_rank=64, stream_rank=64, n_streams=4, n_task=3, cml_rank=32, cml_gain=0.1, dialog_steps=1, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15, r_base=R_EDGE)

class Beta1LM(nn.Module):

    def __init__(self, vocab_size=2048, d_belief=512, embed_rank=64, max_pos=512, chaos_rank=96, n_layers=3, tau_schedule=None, inter_rank=64, stream_rank=64, n_streams=4, n_task=3, cml_rank=32, cml_gain=0.1, dialog_steps=1, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15, r_base=R_EDGE):
        super().__init__()
        self.V = int(vocab_size)
        self.d = int(d_belief)
        self.k = int(embed_rank)
        self.max_pos = int(max_pos)
        self.dialog_steps = int(dialog_steps)
        self.cml_gain = float(cml_gain)
        self.style_dim = int(style_dim)
        self.pad_id, self.bos_id, self.eos_id = (int(pad_id), int(bos_id), int(eos_id))
        self.lam_gain = float(lam_gain)
        self.tok_low = nn.Embedding(self.V, self.k)
        self.tok_up = nn.Linear(self.k, self.d, bias=False)
        self.pos = nn.Embedding(self.max_pos, self.d)
        nn.init.normal_(self.tok_low.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.streams = MultiStreamBelief(self.d, n_streams=n_streams, rank=stream_rank, n_task=n_task)
        sched = tuple(DEFAULT_TAU_SCHEDULE) if tau_schedule is None else tuple(tau_schedule)
        self.core = StackedChaoticCore(self.d, self.d, rank=chaos_rank, n_layers=n_layers, tau_schedule=sched, inter_rank=inter_rank, r_base=r_base)
        self.film = DynamicsFiLM(self.style_dim, self.d)
        self.cml = CoupledMapLattice(self.d, self.d, rank=cml_rank)
        self.ln = nn.LayerNorm(self.d)
        self.out_down = nn.Linear(self.d, self.k, bias=False)
        self.head_bias = nn.Parameter(torch.zeros(self.V))

    def config(self):
        return dict(vocab_size=self.V, d_belief=self.d, embed_rank=self.k, max_pos=self.max_pos, chaos_rank=self.core.k, n_layers=self.core.L, tau_schedule=[float(x) for x in self.core.tau_bias.tolist()], inter_rank=self.core.inter_rank, stream_rank=self.streams.k, n_streams=self.streams.S, n_task=self.streams.n_task, cml_rank=self.cml.rank, cml_gain=self.cml_gain, dialog_steps=self.dialog_steps, style_dim=self.style_dim, pad_id=self.pad_id, bos_id=self.bos_id, eos_id=self.eos_id, lam_gain=self.lam_gain, r_base=float(self.core.cells[0].r_base))

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def gguf_items(self):
        return [(f'uai_reason.fr1.lm.{k}', t.detach().cpu().numpy().astype(np.float32)) for k, t in self.state_dict().items()]

    @classmethod
    def from_config(cls, cfg, state=None):
        m = cls(vocab_size=cfg['vocab_size'], d_belief=cfg['d_belief'], embed_rank=cfg['embed_rank'], max_pos=cfg['max_pos'], chaos_rank=cfg['chaos_rank'], n_layers=cfg['n_layers'], tau_schedule=tuple(cfg['tau_schedule']), inter_rank=cfg['inter_rank'], stream_rank=cfg['stream_rank'], n_streams=cfg['n_streams'], n_task=cfg['n_task'], cml_rank=cfg['cml_rank'], cml_gain=cfg['cml_gain'], dialog_steps=cfg['dialog_steps'], style_dim=cfg['style_dim'], pad_id=cfg['pad_id'], bos_id=cfg['bos_id'], eos_id=cfg['eos_id'], lam_gain=cfg['lam_gain'], r_base=cfg['r_base'])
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

    def logits_from(self, fused):
        h = self.out_down(self.ln(fused))
        return h @ self.tok_low.weight.T + self.head_bias

    def step_token(self, streams, tok, pos, film, ordered=False, phase=0.0, confidence=0.5, task=0, trace=False):
        c = self.embed(tok, pos)
        f0, w = self.streams.fuse(streams, task=task, phase=phase, confidence=confidence)
        f1 = f0
        cml_info = None
        if self.dialog_steps > 0:
            h = self.cml.to_state(f0)
            r_eff = self.core.layer_r_eff(0, film[2], ordered=ordered)
            eps = sync = xs = None
            for _ in range(self.dialog_steps):
                h, eps, sync, xs = self.cml.step(h, c, film[2], r=r_eff)
            f1 = f0 + self.cml_gain * (h - 0.5)
            if trace:
                cml_info = dict(epsilon=float(eps.detach().mean()), sync_error=float(sync.detach().mean()), x=float(xs.detach().mean()))
        out = self.core.step(f1, c, film=film, return_lyap=True, ordered=ordered, return_trace=trace)
        f2 = out['belief']
        new_streams = self.streams.scatter(streams, f0, f2, w)
        lam = float(out['lambdas'].detach().mean())
        layers = out.get('layers')
        return (new_streams, self.logits_from(f2), lam, cml_info, layers)

    def init_streams(self, B, device=None, dtype=None):
        return self.streams.init_state(B, device, dtype)

    def _positions(self, B, start, T, device):
        if T and (start < 0 or start + T > self.max_pos):
            self.pos_index(start, T - 1)
        return torch.arange(start, start + T, device=device)

    def forward(self, ids, style=None, tau=None, ordered=False, init_streams=None, start_pos=0, return_trace=False, phase=None, confidence=0.5, task=0):
        B, T = ids.shape
        film = self.film_from(B, style, tau)
        ph = float(film[2].detach().mean()) if phase is None else float(phase)
        s = self.init_streams(B, ids.device) if init_streams is None else init_streams
        logits, lams, trace = ([], [], [])
        pos_all = self._positions(B, start_pos, T, ids.device)
        for t in range(T):
            pos = pos_all[t].expand(B)
            s, lg, lam, ci, layers = self.step_token(s, ids[:, t], pos, film, ordered, ph, confidence, task, trace=return_trace)
            logits.append(lg)
            lams.append(lam)
            if return_trace:
                trace.append(dict(step=start_pos + t, lambda_=lam, cml=ci, layers=layers))
        if logits:
            logits = torch.stack(logits, dim=1)
            lambdas = torch.tensor(lams, dtype=film[2].dtype, device=ids.device)
        else:
            logits = torch.empty(B, 0, self.V, dtype=film[2].dtype, device=ids.device)
            lambdas = torch.empty(0, dtype=film[2].dtype, device=ids.device)
        out = dict(logits=logits, streams=s, lambdas=lambdas)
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
        return float((logits.argmax(-1)[mask] == tgt[mask]).float().mean())

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=32, temperature=0.9, top_k=20, top_p=0.95, repetition_penalty=1.15, tau=None, style=None, ordered=False, seed=0, init_streams=None, phase=None, confidence=0.5, task=0, return_trace=False):
        self.eval()
        if not prompt_ids:
            prompt_ids = [self.bos_id]
        prompt_ids = list(prompt_ids)[:self.max_pos]
        device = self.tok_low.weight.device
        ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        film = self.film_from(1, style, tau)
        ph = float(film[2].detach().mean()) if phase is None else float(phase)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        s = self.init_streams(1, device) if init_streams is None else init_streams
        lam, last_logits, pending = (0.0, None, None)
        for t in range(len(prompt_ids)):
            pos = torch.full((1,), self.pos_index(0, t), dtype=torch.long, device=device)
            s, last_logits, lam, ci, layers = self.step_token(s, ids[:, t], pos, film, ordered, ph, confidence, task, trace=return_trace)
            pending = dict(cml=ci, layers=layers)
        out = list(prompt_ids)
        trace = []
        budget = min(int(max_new_tokens), self.max_pos - len(prompt_ids))
        for i in range(budget):
            temp_eff = temperature * (1.0 + self.lam_gain * math.tanh(lam))
            nxt = _BaseLM._sample(last_logits[0], temp_eff, top_k, top_p, repetition_penalty, out, gen)
            out.append(nxt)
            if return_trace:
                trace.append(dict(step=i, token=nxt, lambda_=lam, temperature=temp_eff, tau=tau, cml=pending['cml'], layers=pending['layers']))
            if nxt == self.eos_id:
                break
            pos = torch.full((1,), self.pos_index(0, len(prompt_ids) + i), dtype=torch.long, device=device)
            tok = torch.tensor([nxt], dtype=torch.long, device=device)
            s, last_logits, lam, ci, layers = self.step_token(s, tok, pos, film, ordered, ph, confidence, task, trace=return_trace)
            pending = dict(cml=ci, layers=layers)
        res = dict(ids=out, new_tokens=out[len(prompt_ids):], stopped_by_eos=out[-1] == self.eos_id)
        if return_trace:
            res['trace'] = trace
        return res
