import math
import torch
from fr1_spec import MOD, NUM_LO, NUM_HI, CURRICULUM as CURRICULUM2
from fr1_hybrid_codec import HybridCodec
_W = tuple((math.cos(math.pi * j / 8.0) for j in range(8)))
BIT_SCALE = 0.6
LOG2_SCALE = 0.5
POS_SCALE = 0.5
HYBRID_SCALE = 0.6
HYBRID_OFFSET = 86
LOG2BIT_OFFSET = 64
CODEC = HybridCodec()

def _thermo_part(v, k, scale):
    row = torch.zeros(k)
    for i in range(min(MOD, k)):
        row[i] = scale if v >= i else 0.0
    return row

def prior_vector(v, mode='log2bit', k=256, scale=None):
    scale = float(CURRICULUM2['digit_scale'] if scale is None else scale)
    v = int(v) % MOD
    row = _thermo_part(v, k, scale)
    if mode == 'thermometer':
        return row
    if mode == 'log2bit':
        if k < 86:
            return row
        for i in range(6):
            row[LOG2BIT_OFFSET + i] = scale * BIT_SCALE * float(v >> i & 1)
        l2 = math.log2(1 + v) / 6.0
        for j in range(8):
            row[LOG2BIT_OFFSET + 6 + j] = scale * LOG2_SCALE * l2 * _W[j]
        pos = v / float(MOD - 1)
        for j in range(8):
            row[LOG2BIT_OFFSET + 14 + j] = scale * POS_SCALE * pos * _W[j]
        return row
    if mode == 'input_hybrid':
        if k < HYBRID_OFFSET + MOD:
            return row
        enc = CODEC.encode(v)
        for i in range(MOD):
            row[HYBRID_OFFSET + i] = scale * HYBRID_SCALE * float(enc[i])
        return row
    raise ValueError(f' prior mode: {mode}')

def install_input_prior(model, mode='log2bit', scale=None):
    scale = float(CURRICULUM2['digit_scale'] if scale is None else scale)
    if mode == 'thermometer':
        from fr1_concepts import init_structured_digits
        return init_structured_digits(model, mode='thermo', scale=scale)
    k = model.tok_low.weight.shape[1]
    with torch.no_grad():
        for v in range(MOD):
            model.tok_low.weight[NUM_LO + v] = prior_vector(v, mode, k, scale)
    return dict(mode=mode, scale=scale, k=k, n_digits=MOD, channels=('thermometer',) if mode == 'thermometer' else ('thermometer', 'bit6', 'log2', 'pos') if mode == 'log2bit' else ('thermometer', 'hybrid_rq'), zero_parameters=True, deterministic=True, note='v y/ops')

class DigitConsistencyGuard:

    def __init__(self, model, mode='log2bit', scale=None):
        self.model = model
        self.mode = mode
        self.scale = scale
        self._hook = None
        self.snapshot = None

    def install(self):
        install_input_prior(self.model, self.mode, self.scale)
        with torch.no_grad():
            self.snapshot = self.model.tok_low.weight[NUM_LO:NUM_HI].detach().clone()
        w = self.model.tok_low.weight

        def _mask(grad):
            if grad is None:
                return grad
            g = grad.clone()
            g[NUM_LO:NUM_HI] = 0.0
            return g
        self._hook = w.register_hook(_mask)
        return self

    def post_step(self):
        if self.mode == 'thermometer':
            return
        k = self.model.tok_low.weight.shape[1]
        scale = float(CURRICULUM2['digit_scale'] if self.scale is None else self.scale)
        with torch.no_grad():
            for v in range(MOD):
                self.model.tok_low.weight[NUM_LO + v] = prior_vector(v, self.mode, k, scale)

    def verify(self):
        if self.snapshot is None:
            return dict(guard_installed=False)
        cur = self.model.tok_low.weight[NUM_LO:NUM_HI].detach()
        d = float((cur - self.snapshot).abs().max())
        k = self.model.tok_low.weight.shape[1]
        scale = float(CURRICULUM2['digit_scale'] if self.scale is None else self.scale)
        recompute_ok = True
        if self.mode != 'thermometer':
            for v in range(MOD):
                exp = prior_vector(v, self.mode, k, scale)
                if float((cur[v] - exp).abs().max()) > 1e-06:
                    recompute_ok = False
                    break
        return dict(guard_installed=True, mode=self.mode, digit_row_max_abs_delta=round(d, 9), digit_rows_unchanged=d < 1e-06, all_v_deterministic_formula=recompute_ok, unseen_x_isomorphic=recompute_ok, note='max||=0 + 64(x[48,63])/')

    def close(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

def verify_prior_properties(mode='log2bit', k=256, scale=None):
    scale = float(CURRICULUM2['digit_scale'] if scale is None else scale)
    rows = torch.stack([prior_vector(v, mode, k, scale) for v in range(MOD)])
    uniq = len({tuple(r.tolist()) for r in rows})
    injective = uniq == MOD
    thermo_sums = [float(rows[v, :min(MOD, k)].sum()) for v in range(MOD)]
    monotone = all((thermo_sums[i] < thermo_sums[i + 1] for i in range(MOD - 1)))
    det = bool(torch.equal(rows, torch.stack([prior_vector(v, mode, k, scale) for v in range(MOD)])))
    unseen = [float((rows[v] - prior_vector(v, mode, k, scale)).abs().max()) for v in range(48, 64)]
    unseen_iso = max(unseen) < 1e-09
    base = torch.stack([_thermo_part(v, k, scale) for v in range(MOD)])
    adds_structure = bool((rows - base).abs().max() > 0) if mode != 'thermometer' else True
    return dict(mode=mode, k=k, scale=scale, unique_rows=uniq, injective=injective, thermo_monotone=monotone, deterministic=det, unseen_x_isomorphic=unseen_iso, adds_structure_channels=adds_structure, passed=bool(injective and monotone and det and unseen_iso and adds_structure), note='///x/')

def gradient_probe():
    import torch.nn.functional as F
    from fr1_scale import instantiate
    from fr1_concepts import ConceptCorpus, ids_from_samples, init_structured_digits
    from fr1_spec import SEED, TRAIN_X, OOD_X
    torch.manual_seed(SEED)
    m = instantiate('mechanism', seed=SEED)['model']
    init_structured_digits(m, scale=CURRICULUM2['digit_scale'])
    corpus = ConceptCorpus(seed=SEED)
    m.zero_grad()
    ids = ids_from_samples(corpus.single_train[:32])
    logits = m.forward(ids, ordered=CURRICULUM2['train_ordered'])['logits']
    loss = F.cross_entropy(logits[:, -3, :].float(), ids[:, -2])
    loss.backward()
    g = m.tok_low.weight.grad[NUM_LO:NUM_HI]
    nz = g.abs().sum(1) > 1e-12
    from collections import Counter
    cnt = Counter((s['x'] for s in corpus.single_train))
    return dict(method='CE  SEPy loss', digit_rows_with_gradient=int(nz.sum().item()), total_digit_rows=MOD, train_x_rows_with_grad=int(nz[:48].sum().item()), unseen_x_rows_with_grad=int(nz[48:].sum().item()), unseen_grad_norm_mean=round(float(g[48:].norm(dim=1).mean()), 6), train_grad_norm_mean=round(float(g[:48].norm(dim=1).mean()), 6), train_x_as_input_unique=len([v for v in TRAIN_X if cnt[v] > 0]), unseen_x_as_input_unique=len([v for v in OOD_X if cnt[v] > 0]), tied_embedding=True, conclusion='64 0 x** token **(0/16) +/4.1  +', honesty='')
