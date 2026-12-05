import random
import torch
import torch.nn.functional as F
from fr1_spec import CURRICULUM, CONCEPT_ID, NOVEL_CONCEPTS, TAU_OLD, TAU_NEW, STRATEGIES
from fr1_concepts import ids_from_samples
EWC_SCOPE_PREFIX = ('head_bias', 'out_down.', 'ln.', 'tok_low.')
IO_PREFIX = ('tok_low', 'tok_up', 'pos.', 'out_down', 'ln.', 'head_bias')

def _in_scope(name, scope):
    return any((name.startswith(p) for p in scope))

class OnlineLearner:

    def __init__(self, model, corpus, strategy, lr, device='cpu', seed=0, ewc_scope=EWC_SCOPE_PREFIX, optimizer='sgd', train_scope='io_only'):
        assert strategy in STRATEGIES, f': {strategy}'
        assert optimizer in ('sgd', 'adam')
        assert train_scope in ('all', 'io_only', 'backbone_only')
        self.model = model
        self.corpus = corpus
        self.strategy = strategy
        self.lr = float(lr)
        self.device = device
        self.seed = int(seed)
        self.scope = tuple(ewc_scope)
        self.optimizer_name = optimizer
        self.train_scope = train_scope
        self._hooks = []
        self.anchor = None
        self.fisher = None
        self.lam = float(CURRICULUM['ewc_lambda'])
        self.replay_pool = corpus.replay_pool()
        self.opt = None
        self.reset_trainable()
        self._rebuild_optimizer()
        self.steps = 0
        self.loss_hist = []

    def reset_trainable(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for p in self.model.parameters():
            p.requires_grad_(True)
        if self.train_scope == 'io_only':
            for n, p in self.model.named_parameters():
                if not any((n.startswith(pre) for pre in IO_PREFIX)):
                    p.requires_grad_(False)
        elif self.train_scope == 'backbone_only':
            for n, p in self.model.named_parameters():
                if any((n.startswith(pre) for pre in IO_PREFIX)):
                    p.requires_grad_(False)
        if self.strategy == 'freeze_isolation':
            for n, p in self.model.named_parameters():
                p.requires_grad_(n == 'head_bias' or n == 'tok_low.weight')
            mask = torch.zeros_like(self.model.tok_low.weight)
            for c in NOVEL_CONCEPTS:
                mask[CONCEPT_ID[c]] = 1.0
            w = self.model.tok_low.weight
            self._hooks.append(w.register_hook(lambda g: g * mask))
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.n_trainable = sum((p.numel() for p in self.trainable))
        self.n_total = sum((p.numel() for p in self.model.parameters()))
        if self.opt is not None:
            self._rebuild_optimizer()
        return self.n_trainable

    def _rebuild_optimizer(self):
        P = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(P, lr=self.lr) if self.optimizer_name == 'adam' else torch.optim.SGD(P, lr=self.lr)
        return self.opt

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def install_ewc(self, anchor, fisher):
        self.anchor, self.fisher = (anchor, fisher)

    def compute_ewc(self, pool=None, batch=32):
        pool = pool or self.corpus.ewc_sample_pool()
        anchor = {n: p.detach().clone() for n, p in self.model.named_parameters() if _in_scope(n, self.scope)}
        fisher = {n: torch.zeros_like(p) for n, p in anchor.items()}
        groups = {}
        for s in pool:
            groups.setdefault(len(s['ids']), []).append(s)
        n_batches = 0
        for _, g in groups.items():
            for i in range(0, len(g), batch):
                sub = g[i:i + batch]
                ids = ids_from_samples(sub).to(self.device)
                self.model.zero_grad(set_to_none=True)
                loss = self.y_position_loss(self.model, ids, ordered=bool(CURRICULUM['train_ordered']))
                loss.backward()
                for n, p in self.model.named_parameters():
                    if n in fisher and p.grad is not None:
                        fisher[n] += p.grad.detach() ** 2
                n_batches += 1
        if n_batches:
            for n in fisher:
                fisher[n] /= float(n_batches)
        self.model.zero_grad(set_to_none=True)
        self.install_ewc(anchor, fisher)
        return dict(scope=list(self.scope), n_scope_params=sum((v.numel() for v in anchor.values())), n_batches=n_batches, note='empirical Fisherbatch/ 8GB')

    def _ewc_penalty(self):
        if self.anchor is None:
            return 0.0
        pen = 0.0
        for n, p in self.model.named_parameters():
            if n in self.anchor:
                pen = pen + (self.fisher[n] * (p - self.anchor[n]).pow(2)).sum()
        return 0.5 * self.lam * pen

    @staticmethod
    def y_position_loss(model, ids, tau=None, ordered=False):
        logits = model.forward(ids, tau=tau, ordered=ordered)['logits']
        return F.cross_entropy(logits[:, -3, :].float(), ids[:, -2])

    def _group_loss(self, samples, tau=None):
        groups = {}
        for s in samples:
            groups.setdefault(len(s['ids']), []).append(s)
        total, n = (0.0, 0)
        for _, g in sorted(groups.items()):
            ids = ids_from_samples(g).to(self.device)
            l = self.y_position_loss(self.model, ids, tau=tau, ordered=bool(CURRICULUM['train_ordered']))
            total = total + l * len(g)
            n += len(g)
        return (total / max(n, 1), n)

    def step(self, samples, tau=None, replay_samples=None, replay_tau=None):
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        loss, n = self._group_loss(samples, tau)
        r_n = 0
        if replay_samples:
            rl, r_n = self._group_loss(replay_samples, replay_tau)
            loss = (loss * n + rl * r_n) / max(n + r_n, 1)
        if self.strategy == 'ewc':
            loss = loss + self._ewc_penalty()
        loss.backward()
        self.opt.step()
        self.steps += 1
        self.loss_hist.append(float(loss.detach()))
        return dict(step=self.steps, loss=float(loss.detach()), n_main=n, n_replay=r_n, tau=tau)

    def replay_batch(self, batch, rng=None):
        rng = rng or random.Random(self.seed + self.steps)
        k = max(1, int(batch * CURRICULUM['replay_frac']))
        return [rng.choice(self.replay_pool) for _ in range(k)]

    def probe(self):
        out = {}
        novel_ids = [CONCEPT_ID[c] for c in NOVEL_CONCEPTS]
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            flat = p.detach().reshape(-1)
            if flat.numel() <= 16:
                idx = torch.arange(flat.numel())
            else:
                idx = torch.linspace(0, flat.numel() - 1, 16).long()
            if n == 'tok_low.weight':
                k = flat.numel() // self.model.V
                extra = [cid * k + j for cid in novel_ids if cid * k < flat.numel() for j in range(min(8, k))]
                idx = torch.cat([idx, torch.tensor(extra, dtype=torch.long)]).unique()
            out[n] = dict(idx=idx.clone(), val=flat[idx].clone().cpu())
        return out

    @staticmethod
    def diff_probe(before, after):
        names = sorted(set(before) & set(after))
        max_d, changed = (0.0, 0)
        for n in names:
            d = float((before[n]['val'] - after[n]['val']).abs().max())
            max_d = max(max_d, d)
            changed += int(d > 0)
        return dict(max_abs_delta=max_d, n_tensors=len(names), n_tensors_changed=changed, weights_really_updated=max_d > 0 and changed > 0, method='16')

    def info(self):
        return dict(strategy=self.strategy, lr=self.lr, n_trainable=self.n_trainable, n_total=self.n_total, trainable_frac=round(self.n_trainable / self.n_total, 6), train_scope=self.train_scope, optimizer='Adam' if self.optimizer_name == 'adam' else 'SGD(no momentum, stateless)', ewc_scope=list(self.scope) if self.strategy == 'ewc' else None, steps=self.steps)

def verify_position_alignment(model, corpus, seed=0):
    torch.manual_seed(seed)
    from fr1_spec import NUM_LO
    groups = {}
    for s in corpus.single_train[:4] + corpus.pair_train[:4] + corpus.tri_train[:4]:
        groups.setdefault(len(s['ids']), []).append(s)
    max_diff, label_ok, n = (0.0, True, 0)
    model.eval()
    with torch.no_grad():
        for g in groups.values():
            full = ids_from_samples(g)
            pref = torch.tensor([s['prefix'] for s in g], dtype=torch.long)
            od = bool(CURRICULUM['train_ordered'])
            lf = model.forward(full, ordered=od)['logits'][:, -3, :]
            lp = model.forward(pref, ordered=od)['logits'][:, -1, :]
            max_diff = max(max_diff, float((lf - lp).abs().max()))
            label_ok &= all((int(t[-2]) == NUM_LO + s['y'] for t, s in zip(full, g)))
            n += len(g)
    return dict(n_samples=n, n_groups=len(groups), max_logit_diff=max_diff, label_matches_y=label_ok, aligned=max_diff < 1e-05 and label_ok, note='full[:, -3] (SEPy ) == prefix[:, -1] ()')

def phase_tau_for(strategy, is_novel):
    if strategy != 'phase_gated':
        return None
    return TAU_NEW if is_novel else TAU_OLD
