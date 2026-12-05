import torch
import torch.nn as nn
from fr1_chaos import GatedChaoticCell, effective_r, R_EDGE, TAU_LIMIT, _tau_scalar
DEFAULT_TAU_SCHEDULE = (0.0, -0.3, 0.2)
LAYER_ROLES = ('explore(edge)', 'refine(ordered)', 'associate(weak-chaos)')

class StackedChaoticCore(nn.Module):

    def __init__(self, d=512, ctx_dim=512, rank=96, n_layers=3, tau_schedule=DEFAULT_TAU_SCHEDULE, r_base=R_EDGE, learn_r=True, inter_rank=64, eta=0.1):
        super().__init__()
        self.d = int(d)
        self.cd = int(ctx_dim)
        self.k = int(rank)
        self.L = int(n_layers)
        self.inter_rank = int(inter_rank)
        if self.L < 1:
            raise ValueError('n_layers >= 1')
        self.cells = nn.ModuleList([GatedChaoticCell(self.d, self.cd, rank=self.k, r_base=r_base, eta=eta, learn_r=learn_r) for _ in range(self.L)])
        self.inters = nn.ModuleList([nn.Sequential(nn.Linear(self.d, self.inter_rank, bias=False), nn.Linear(self.inter_rank, self.d, bias=False)) for _ in range(self.L - 1)])
        self.lns = nn.ModuleList([nn.LayerNorm(self.d) for _ in range(self.L - 1)])
        sched = list(tau_schedule)[:self.L]
        while len(sched) < self.L:
            sched.append(0.0)
        self.register_buffer('tau_bias', torch.tensor(sched, dtype=torch.float32))

    def config(self):
        return dict(d=self.d, ctx_dim=self.cd, rank=self.k, n_layers=self.L, tau_schedule=[float(x) for x in self.tau_bias.tolist()], r_base=float(self.cells[0].r_base), learn_r=bool(self.cells[0].learn_r), inter_rank=self.inter_rank)

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def fullrank_equivalent_params(self):
        core = sum((c.fullrank_equivalent_params() for c in self.cells))
        return core + (self.L - 1) * self.d * self.d

    def layer_r_eff(self, i, tau=None, ordered=False):
        t = self._layer_tau(i, tau, dtype=self.cells[0].r_raw.dtype, device=self.cells[0].r_raw.device)
        return effective_r(self.cells[i].r_param, t, ordered=ordered)

    def _layer_tau(self, i, tau, dtype, device):
        if tau is None:
            t = torch.zeros(1, 1, dtype=dtype, device=device)
        elif torch.is_tensor(tau):
            t = tau.to(dtype=dtype, device=device)
            if not torch.is_floating_point(t):
                t = t.float()
            if t.dim() == 0:
                t = t.reshape(1, 1)
            elif t.dim() == 1:
                t = t.unsqueeze(-1)
        else:
            t = torch.as_tensor(tau)
            if not torch.is_floating_point(t):
                t = t.float()
            t = t.to(dtype=dtype, device=device)
            if t.dim() == 0:
                t = t.reshape(1, 1)
            elif t.dim() == 1:
                t = t.unsqueeze(-1)
        return (t + self.tau_bias[i]).clamp(-TAU_LIMIT, TAU_LIMIT)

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
                b_i = self.lns[i](b_i + self.inters[i](b_i))
            b = b_i
            lam_i = ly.mean(dim=-1, keepdim=True)
            lams.append(lam_i)
            if return_trace:
                r_i = effective_r(cell.r_param, t_i, ordered=ordered)
                layers.append(dict(layer=i, role=LAYER_ROLES[i] if i < len(LAYER_ROLES) else f'layer{i}', tau=float(_tau_scalar(t_i).detach().mean()), r_eff=float(r_i.detach().mean()), lyap=float(lam_i.detach().mean()), x=float(torch.sigmoid(b_i).detach().mean())))
        out = dict(belief=b, lambdas=torch.cat(lams, dim=-1))
        if return_trace:
            out['layers'] = layers
        return out
