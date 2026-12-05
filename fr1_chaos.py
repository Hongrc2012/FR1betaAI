import torch
import torch.nn as nn
import torch.nn.functional as F
R_EDGE = 3.8284
R_CHAOS_ONSET = 3.5699
R_ORDERED_CAP = 2.9
R_ORDERED_MIN = 2.0
R_LOGISTIC_MAX = 4.0
R_SPAN = 0.15
TAU_LIMIT = 0.5

def _tau_scalar(tau, dtype=None, device=None):
    if tau is None:
        return None
    if torch.is_tensor(tau):
        t = tau if dtype is None else tau.to(dtype=dtype, device=device if device is not None else tau.device)
        if not torch.is_floating_point(t):
            t = t.float()
    else:
        t = torch.as_tensor(tau)
        if not torch.is_floating_point(t):
            t = t.float()
        if dtype is not None:
            t = t.to(dtype=dtype, device=device if device is not None else t.device)
    if t.dim() == 0:
        return t.reshape(1, 1)
    if t.dim() == 1:
        return t.unsqueeze(-1)
    return t.mean(dim=-1, keepdim=True)

def effective_r(r_param, tau=None, ordered=False):
    if ordered:
        base = R_ORDERED_CAP + 0.15 * torch.tanh((r_param - R_ORDERED_CAP) / 0.5)
        if tau is None:
            return base
        t = _tau_scalar(tau, dtype=r_param.dtype, device=r_param.device)
        ratio = (t / TAU_LIMIT).clamp(-1.0, 1.0)
        span = R_ORDERED_CAP - R_ORDERED_MIN
        return (base + 0.5 * span * ratio).clamp(R_ORDERED_MIN, R_CHAOS_ONSET - 0.001)
    if tau is None:
        return r_param
    ratio = _tau_scalar(tau, dtype=r_param.dtype, device=r_param.device) / TAU_LIMIT
    pos = ratio.clamp(min=0.0)
    neg = (-ratio).clamp(min=0.0)
    return r_param + (R_LOGISTIC_MAX - r_param) * pos - (r_param - R_ORDERED_MIN) * neg

def logistic_map(x, r):
    x = torch.as_tensor(x, dtype=torch.float32)
    r = torch.as_tensor(r, dtype=torch.float32)
    return (r * x * (1.0 - x)).clamp(0.0001, 1.0 - 0.0001)

def epsilon_from_tau(tau, eps_base=0.5, eps_kappa=0.6):
    t = _tau_scalar(tau)
    if t is None:
        return torch.tensor([[eps_base]])
    return (eps_base - eps_kappa * t.float()).clamp(0.05, 0.95)

class GatedChaoticCell(nn.Module):

    def __init__(self, belief_dim, ctx_dim, rank=64, r_base=R_EDGE, eta=0.1, learn_r=True, chaos_w=0.25):
        super().__init__()
        self.d = int(belief_dim)
        self.cd = int(ctx_dim)
        self.k = int(rank)
        self.din = self.d + self.cd
        self.eta = float(eta)
        self.chaos_w = float(chaos_w)
        self.z_dn = nn.Linear(self.din, self.k, bias=True)
        self.z_up = nn.Linear(self.k, self.d, bias=True)
        self.r_dn = nn.Linear(self.din, self.k, bias=True)
        self.r_up = nn.Linear(self.k, self.d, bias=True)
        self.c_dn = nn.Linear(self.din, self.k, bias=True)
        self.c_up = nn.Linear(self.k, self.d, bias=True)
        self.k_dn = nn.Linear(self.cd, self.k, bias=False)
        self.k_up = nn.Linear(self.k, self.d, bias=False)
        self.r_base = float(r_base)
        self.r_span = float(R_SPAN)
        if learn_r:
            self.r_raw = nn.Parameter(torch.zeros(self.d))
        else:
            self.register_buffer('r_raw', torch.zeros(self.d))
        self.learn_r = bool(learn_r)

    @property
    def r_param(self):
        return self.r_base + self.r_span * torch.tanh(self.r_raw)

    def fullrank_equivalent_params(self):
        return 3 * (self.din * self.d + self.d)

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
        chaos_term = gain * (4.0 * x * (1.0 - x)) * self.chaos_w
        couple = self.k_up(self.k_dn(c))
        lc = h_main + chaos_term + self.eta * torch.tanh(couple)
        if gamma is not None:
            lc = gamma * lc + beta
        new = (1.0 - z) * b + z * lc
        if not return_lyap:
            return new
        phase = torch.log(eff_r.clamp(min=0.001) / R_CHAOS_ONSET)
        shape = torch.log(torch.abs(1.0 - 2.0 * x) + 0.001)
        shape = (shape - shape.mean(dim=-1, keepdim=True)).clamp(-1.0, 1.0)
        lyap = phase + 0.3 * shape
        return (new, lyap)
ReasoningCell = GatedChaoticCell

class CoupledMapLattice(nn.Module):

    def __init__(self, belief_dim, query_dim, rank=32, eps_base=0.5, eps_kappa=0.6):
        super().__init__()
        self.d = int(belief_dim)
        self.qd = int(query_dim)
        self.rank = int(rank)
        self.eps_base = float(eps_base)
        self.eps_kappa = float(eps_kappa)
        self.q_dn = nn.Linear(self.qd, self.rank, bias=False)
        self.q_up = nn.Linear(self.rank, self.d, bias=False)
        self.probe = nn.Parameter(torch.randn(self.d) * 0.02)

    def to_state(self, belief):
        return torch.sigmoid(0.15 * belief + self.probe)

    def coupling(self, h_prev, query):
        q = self.q_up(self.q_dn(query))
        return torch.sigmoid(q + 0.5 * (h_prev - 0.5))

    @staticmethod
    def _r_scalar(r):
        if r is None:
            return R_EDGE
        return float(torch.as_tensor(r).detach().mean().clamp(1.0, R_LOGISTIC_MAX))

    def step(self, h_prev, query, tau, r=None):
        eps = epsilon_from_tau(tau, self.eps_base, self.eps_kappa).to(h_prev.dtype)
        r_s = self._r_scalar(r)
        lg = logistic_map(h_prev, r_s).to(h_prev.dtype)
        cp = self.coupling(h_prev, query)
        h_t = (1.0 - eps) * lg + eps * cp
        sync_err = (lg - cp).abs().mean(dim=-1, keepdim=True)
        x_scalar = h_t.mean(dim=-1)
        return (h_t, eps, sync_err, x_scalar)

    def run(self, belief, query, tau, n_steps, r=None):
        h = self.to_state(belief)
        r_s = self._r_scalar(r)
        records = []
        for _ in range(int(n_steps)):
            h, eps, se, xs = self.step(h, query, tau, r=r_s)
            records.append({'x': float(xs.flatten()[0].item()), 'x_mean': float(h.mean().item()), 'epsilon': float(eps.flatten()[0].item()), 'sync_error': float(se.flatten()[0].item()), 'r': float(r_s)})
        return (h, records)

class DynamicsFiLM(nn.Module):

    def __init__(self, style_dim, belief_dim):
        super().__init__()
        self.d = int(belief_dim)
        self.proj = nn.Linear(style_dim, 3 * self.d, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        pw = torch.zeros(style_dim)
        for idx, val in ((4, -1.0), (5, 1.0), (7, 0.5)):
            pw[idx % style_dim] += val
        self.register_buffer('phase_w', pw)
        self.register_buffer('phase_bias', torch.tensor(0.25))

    def forward(self, style):
        o = self.proj(style)
        g, b, t = o.split(self.d, dim=-1)
        gamma = 1.0 + g
        beta = b
        tau_prior = 0.5 * torch.tanh(style @ self.phase_w + self.phase_bias)
        tau_res = 0.5 * torch.tanh(t)
        tau = (tau_res + tau_prior.unsqueeze(-1).expand_as(tau_res)).clamp(-TAU_LIMIT, TAU_LIMIT)
        return (gamma, beta, tau)

@torch.no_grad()
def self_judge_depth(lyap_traj):
    if isinstance(lyap_traj, (list, tuple)):
        lyap_traj = torch.stack(lyap_traj, dim=0)
    mean_lyap = lyap_traj.mean(dim=0).mean(dim=-1)
    return torch.sigmoid(mean_lyap * 4.0)

def depth_decision(lyap_traj, threshold=0.5):
    score = self_judge_depth(lyap_traj)
    return (score > threshold, score)

def chaotic_decay(strength, base_decay, lyap=None, beta=0.35):
    if lyap is None:
        return strength * base_decay
    chaos = torch.sigmoid(lyap * 4.0).mean(dim=-1, keepdim=True)
    local = base_decay * (1.0 - beta * chaos * (1.0 - strength))
    return strength * local

def knowledge_boundary_signal(sufficiency, thresh=0.45, gain=1.0):
    s = torch.as_tensor(sufficiency, dtype=torch.float32)
    gap = F.relu(float(thresh) - s)
    return (gain * gap / max(float(thresh), 1e-06)).unsqueeze(-1)

@torch.no_grad()
def agent_trigger(sufficiency, mean_lyap, kb, suff_thresh=0.45, lyap_thresh=0.2):
    s = float(torch.as_tensor(sufficiency).flatten()[0])
    k = float(torch.as_tensor(kb).flatten()[0])
    l = float(torch.as_tensor(mean_lyap).flatten()[0])
    low_suff = s < suff_thresh
    boundary = k > 0.0
    unsettled = l > lyap_thresh
    score = max(0.0, (suff_thresh - s) / max(suff_thresh, 1e-06)) + max(0.0, k) + max(0.0, l - lyap_thresh)
    fire = bool(low_suff or boundary or unsettled)
    reasons = []
    if low_suff:
        reasons.append('low_sufficiency(/)')
    if boundary:
        reasons.append('knowledge_boundary(kb>0)')
    if unsettled:
        reasons.append('lyapunov_unsettled(>)')
    return (fire, '+'.join(reasons) if reasons else 'settled()', score)
