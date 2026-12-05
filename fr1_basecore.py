import math
import os
import sys
import torch
import torch.nn as nn
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from fr1_chaos import GatedChaoticCell, CoupledMapLattice, DynamicsFiLM, effective_r, R_EDGE, R_CHAOS_ONSET, _tau_scalar
from fr1_chaos_core import StackedChaoticCore, DEFAULT_TAU_SCHEDULE, LAYER_ROLES
from fr1_belief import MultiStreamBelief
from fr1_stream_lm import Beta1LM
from fr1_scale import _mechanism_cfg
from fr1_spec import SEED

def group_prefixes(n_layers):
    g = dict(IO=('tok_low.', 'tok_up.', 'pos.', 'out_down.', 'ln.', 'head_bias'))
    for i in range(int(n_layers)):
        g['CELL' + str(i)] = ('core.cells.' + str(i) + '.',)
    for i in range(max(0, int(n_layers) - 1)):
        g['INTER' + str(i)] = ('core.inters.' + str(i) + '.', 'core.lns.' + str(i) + '.')
    g['HEAD'] = ('streams.', 'film.', 'cml.')
    return g

class GatedChaoticCellV101(GatedChaoticCell):

    def __init__(self, belief_dim, ctx_dim, rank=64, r_base=R_EDGE, eta=0.1, learn_r=True, chaos_w=1.5, res_gain=0.5):
        super().__init__(belief_dim, ctx_dim, rank=rank, r_base=r_base, eta=eta, learn_r=learn_r, chaos_w=chaos_w)
        self.res_gain = float(res_gain)

    def step(self, b, c, film=None, return_lyap=False, ordered=False):
        cat = torch.cat([b, c], dim=-1)
        z = torch.sigmoid(self.z_up(self.z_dn(cat)))
        rg = torch.sigmoid(self.r_up(self.r_dn(cat)))
        hpre = self.c_up(self.c_dn(torch.cat([c, rg * b], dim=-1)))
        x = torch.sigmoid(hpre).clamp(0.0001, 1 - 0.0001)
        h_main = torch.tanh(hpre)
        gamma = beta = tau = None
        if film is not None:
            if len(film) == 3:
                gamma, beta, tau = film
            else:
                gamma, beta = film
        eff_r = effective_r(self.r_param, tau, ordered=ordered)
        gain = eff_r / R_CHAOS_ONSET - 1.0
        da = getattr(self, 'dynact', None)
        if da is not None:
            h_main = da(hpre, b, gain)
        chaos_term = torch.tanh(gain * (4.0 * x * (1.0 - x)) * self.chaos_w)
        couple = self.k_up(self.k_dn(c))
        lc = h_main + chaos_term + self.eta * torch.tanh(couple)
        if gamma is not None:
            lc = gamma * lc + beta
        new = b + self.res_gain * z * lc
        if not return_lyap:
            return new
        phase = torch.log(eff_r.clamp(min=0.001) / R_CHAOS_ONSET)
        shape = torch.log(torch.abs(1.0 - 2.0 * x) + 0.001)
        shape = (shape - shape.mean(dim=-1, keepdim=True)).clamp(-1.0, 1.0)
        lyap = phase + 0.3 * shape
        return (new, lyap)

class StackedChaoticCoreV101(StackedChaoticCore):

    def __init__(self, d=512, ctx_dim=512, rank=96, n_layers=3, tau_schedule=DEFAULT_TAU_SCHEDULE, r_base=R_EDGE, learn_r=True, inter_rank=64, eta=0.1, chaos_w=1.5, res_gain=0.5, pre_ln=True, legacy_cell=False):
        nn.Module.__init__(self)
        self.d = int(d)
        self.cd = int(ctx_dim)
        self.k = int(rank)
        self.L = int(n_layers)
        self.inter_rank = int(inter_rank)
        self.pre_ln = bool(pre_ln)
        self.legacy_cell = bool(legacy_cell)
        if legacy_cell:
            self.cells = nn.ModuleList([GatedChaoticCell(self.d, self.cd, rank=self.k, r_base=r_base, eta=eta, learn_r=learn_r, chaos_w=chaos_w) for _ in range(self.L)])
        else:
            self.cells = nn.ModuleList([GatedChaoticCellV101(self.d, self.cd, rank=self.k, r_base=r_base, eta=eta, learn_r=learn_r, chaos_w=chaos_w, res_gain=res_gain) for _ in range(self.L)])
        self.inters = nn.ModuleList([nn.Sequential(nn.Linear(self.d, self.inter_rank, bias=False), nn.Linear(self.inter_rank, self.d, bias=False)) for _ in range(self.L - 1)])
        self.lns = nn.ModuleList([nn.LayerNorm(self.d) for _ in range(self.L - 1)])
        sched = list(tau_schedule)[:self.L]
        while len(sched) < self.L:
            sched.append(0.0)
        self.register_buffer('tau_bias', torch.tensor(sched, dtype=torch.float32))

    def step(self, b, c, film=None, return_lyap=False, ordered=False, return_trace=False):
        gamma = beta = tau = None
        if film is not None:
            if len(film) == 3:
                gamma, beta, tau = film
            else:
                gamma, beta = film
        if gamma is None:
            gamma = torch.ones_like(b)
            beta = torch.zeros_like(b)
        lams, layers = ([], [])
        for i, cell in enumerate(self.cells):
            t_i = self._layer_tau(i, tau, dtype=b.dtype, device=b.device)
            b_i, ly = cell.step(b, c, film=(gamma, beta, t_i), return_lyap=True, ordered=ordered)
            if i < len(self.inters):
                if self.pre_ln:
                    b_i = b_i + self.inters[i](self.lns[i](b_i))
                else:
                    b_i = self.lns[i](b_i + self.inters[i](b_i))
            b = b_i
            lam_i = ly.mean(dim=-1, keepdim=True)
            lams.append(lam_i)
            if return_trace:
                r_i = effective_r(cell.r_param, t_i, ordered=ordered)
                layers.append(dict(layer=i, role=LAYER_ROLES[i] if i < len(LAYER_ROLES) else str(i), tau=float(_tau_scalar(t_i).detach().mean()), r_eff=float(r_i.detach().mean()), lyap=float(lam_i.detach().mean()), x=float(torch.sigmoid(b_i).detach().mean())))
        out = dict(belief=b, lambdas=torch.cat(lams, dim=-1))
        if return_trace:
            out['layers'] = layers
        return out

class Beta1LMV101(Beta1LM):

    def __init__(self, vocab_size=2048, d_belief=512, embed_rank=64, max_pos=512, chaos_rank=96, n_layers=3, tau_schedule=None, inter_rank=64, stream_rank=64, n_streams=4, n_task=3, cml_rank=32, cml_gain=0.1, dialog_steps=1, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15, r_base=R_EDGE, chaos_w=0.25, res_gain=0.5, pre_ln=False, legacy_cell=True, skip_gain=0.0):
        nn.Module.__init__(self)
        self.V = int(vocab_size)
        self.d = int(d_belief)
        self.k = int(embed_rank)
        self.max_pos = int(max_pos)
        self.dialog_steps = int(dialog_steps)
        self.cml_gain = float(cml_gain)
        self.style_dim = int(style_dim)
        self.pad_id, self.bos_id, self.eos_id = (int(pad_id), int(bos_id), int(eos_id))
        self.lam_gain = float(lam_gain)
        self.chaos_w = float(chaos_w)
        self.res_gain = float(res_gain)
        self.pre_ln = bool(pre_ln)
        self.skip_gain = float(skip_gain)
        self.tok_low = nn.Embedding(self.V, self.k)
        self.tok_up = nn.Linear(self.k, self.d, bias=False)
        self.pos = nn.Embedding(self.max_pos, self.d)
        nn.init.normal_(self.tok_low.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.streams = MultiStreamBelief(self.d, n_streams=n_streams, rank=stream_rank, n_task=n_task)
        sched = tuple(DEFAULT_TAU_SCHEDULE) if tau_schedule is None else tuple(tau_schedule)
        self.core = StackedChaoticCoreV101(self.d, self.d, rank=chaos_rank, n_layers=n_layers, tau_schedule=sched, inter_rank=inter_rank, r_base=r_base, chaos_w=chaos_w, res_gain=res_gain, pre_ln=pre_ln, legacy_cell=legacy_cell)
        self.film = DynamicsFiLM(self.style_dim, self.d)
        self.cml = CoupledMapLattice(self.d, self.d, rank=cml_rank)
        self.ln = nn.LayerNorm(self.d)
        self.out_down = nn.Linear(self.d, self.k, bias=False)
        self.head_bias = nn.Parameter(torch.zeros(self.V))

    def config(self):
        d = super().config()
        d.update(chaos_w=self.chaos_w, res_gain=self.res_gain, pre_ln=self.pre_ln, legacy_cell=self.core.legacy_cell, skip_gain=self.skip_gain, build='FR1beta107')
        return d

    def _skip(self, ids):
        return self.tok_up(self.tok_low(ids)).cumsum(dim=1)

    def _positions(self, B, start, T, device):
        if T and (start < 0 or start + T > self.max_pos):
            self.pos_index(start, T - 1)
        return torch.arange(start, start + T, device=device)

    def forward_hidden(self, ids, ordered=False):
        B, T = ids.shape
        film = self.film_from(B)
        ph = film[2].mean()
        s = self.init_streams(B, ids.device)
        sk = self._skip(ids) if self.skip_gain else None
        hidden = []
        out = None
        pos_all = self._positions(B, 0, T, ids.device)
        for t in range(T):
            pos = pos_all[t].expand(B)
            c = self.embed(ids[:, t], pos)
            f0, w = self.streams.fuse(s, task=0, phase=ph, confidence=0.5)
            f1 = f0
            if self.dialog_steps > 0:
                h = self.cml.to_state(f0)
                r_eff = self.core.layer_r_eff(0, film[2], ordered=ordered)
                for _ in range(self.dialog_steps):
                    h, eps, sync, xs = self.cml.step(h, c, film[2], r=r_eff)
                f1 = f0 + self.cml_gain * (h - 0.5)
            out = self.core.step(f1, c, film=film, ordered=ordered)
            f2 = out['belief']
            if sk is not None:
                f2 = f2 + self.skip_gain * sk[:, t, :]
            s = self.streams.scatter(s, f0, out['belief'], w)
            hidden.append(f2)
        if out is None:
            empty = torch.empty(B, 0, self.d, dtype=film[2].dtype, device=ids.device)
            return (empty, dict())
        return (torch.stack(hidden, dim=1), out)

    def forward(self, ids, style=None, tau=None, ordered=False, init_streams=None, start_pos=0, return_trace=False, phase=None, confidence=0.5, task=0):
        B, T = ids.shape
        film = self.film_from(B, style, tau)
        ph = film[2].mean() if phase is None else float(phase)
        s = self.init_streams(B, ids.device) if init_streams is None else init_streams
        sk = self._skip(ids) if self.skip_gain else None
        logits, lams, trace = ([], [], [])
        pos_all = self._positions(B, start_pos, T, ids.device)
        for t in range(T):
            pos = pos_all[t].expand(B)
            c = self.embed(ids[:, t], pos)
            f0, w = self.streams.fuse(s, task=task, phase=ph, confidence=confidence)
            f1 = f0
            cml_info = None
            if self.dialog_steps > 0:
                h = self.cml.to_state(f0)
                r_eff = self.core.layer_r_eff(0, film[2], ordered=ordered)
                for _ in range(self.dialog_steps):
                    h, eps, sync, xs = self.cml.step(h, c, film[2], r=r_eff)
                f1 = f0 + self.cml_gain * (h - 0.5)
                if return_trace:
                    cml_info = dict(epsilon=float(eps.detach().mean()), sync_error=float(sync.detach().mean()), x=float(xs.detach().mean()))
            out = self.core.step(f1, c, film=film, return_lyap=True, ordered=ordered, return_trace=return_trace)
            f2 = out['belief']
            s = self.streams.scatter(s, f0, f2, w)
            if sk is not None:
                f2 = f2 + self.skip_gain * sk[:, t, :]
            lg = self.logits_from(f2)
            lam = out['lambdas'].mean().detach()
            logits.append(lg)
            lams.append(lam)
            if return_trace:
                trace.append(dict(step=start_pos + t, lambda_=float(lam), cml=cml_info, layers=out.get('layers')))
        if logits:
            logits = torch.stack(logits, dim=1)
            lambdas = torch.stack(lams)
        else:
            logits = torch.empty(B, 0, self.V, dtype=film[2].dtype, device=ids.device)
            lambdas = torch.empty(0, dtype=film[2].dtype, device=ids.device)
        res = dict(logits=logits, streams=s, lambdas=lambdas)
        if return_trace:
            res['trace'] = trace
        return res

    @classmethod
    def from_config(cls, cfg, state=None, **kw):
        opts = dict(vocab_size=cfg['vocab_size'], d_belief=cfg['d_belief'], embed_rank=cfg['embed_rank'], max_pos=cfg['max_pos'], chaos_rank=cfg['chaos_rank'], n_layers=cfg['n_layers'], tau_schedule=tuple(cfg['tau_schedule']), inter_rank=cfg['inter_rank'], stream_rank=cfg['stream_rank'], n_streams=cfg['n_streams'], n_task=cfg['n_task'], cml_rank=cfg['cml_rank'], cml_gain=cfg['cml_gain'], dialog_steps=cfg['dialog_steps'], style_dim=cfg['style_dim'], pad_id=cfg['pad_id'], bos_id=cfg['bos_id'], eos_id=cfg['eos_id'], lam_gain=cfg['lam_gain'], r_base=cfg['r_base'])
        for key in ('chaos_w', 'res_gain', 'pre_ln', 'legacy_cell', 'skip_gain'):
            if key in cfg:
                opts[key] = cfg[key]
        opts.update(kw)
        m = cls(**opts)
        if state is not None:
            m.load_state_dict(state)
        return m

def instantiate_v101(seed=SEED, device='cpu', **kw):
    cfg = _mechanism_cfg()
    torch.manual_seed(int(seed))
    m = Beta1LMV101.from_config(cfg, **kw).to(device)
    return dict(model=m, cfg=cfg, params=m.param_count(), build='FR1beta107')

class GroupAdaptiveClipper:

    def __init__(self, model, max_norm=1.0, beta=2.0, ema=0.95, mode='adaptive', n_layers=4):
        self.groups = group_prefixes(n_layers)
        self.max_norm = float(max_norm)
        self.beta = float(beta)
        self.ema = float(ema)
        self.mode = mode
        self.assign = {}
        self.ref = {}
        for n, p in model.named_parameters():
            hit = [g for g, pres in self.groups.items() if any((n.startswith(pre) for pre in pres))]
            self.assign[n] = hit[0] if len(hit) == 1 else 'OTHER'

    def step(self, model):
        packs = {}
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            packs.setdefault(self.assign[n], []).append(p)
        details = {}
        total = 0.0
        pre_total = 0.0
        clipped = 0
        for g, ps in packs.items():
            sq = 0.0
            for p in ps:
                sq += float(p.grad.detach().pow(2).sum())
            gn = math.sqrt(sq)
            if self.mode == 'global':
                thr = self.max_norm
            else:
                r = self.ref.get(g, gn)
                thr = max(self.max_norm, self.beta * r)
                self.ref[g] = self.ema * r + (1.0 - self.ema) * gn
            sc = min(1.0, thr / (gn + 1e-12))
            if sc < 1.0 - 1e-06:
                for p in ps:
                    p.grad.detach().mul_(sc)
                clipped += 1
            total += (gn * sc) ** 2
            pre_total += gn ** 2
            details[g] = dict(grad_norm=round(gn, 6), threshold=round(thr, 6), scale=round(sc, 6), clipped=bool(sc < 1.0 - 1e-06))
        return dict(pre_total_norm=round(math.sqrt(pre_total), 6), total_norm=round(math.sqrt(total), 6), n_groups=len(packs), n_clipped=clipped, clipped_frac=round(clipped / max(1, len(packs)), 6), groups=details)
