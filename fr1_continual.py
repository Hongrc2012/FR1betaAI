import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_spec import NUM_LO
from fr1_concepts import ids_from_samples, match_from_logits

class AdapterBank:

    def __init__(self, model, rank=16):
        self.model = model
        self.rank = int(rank)
        self.V = model.V
        self.D = model.out_down.out_features
        self.adapters = {}
        self.active_tokens = None
        self._orig_logits_from = model.logits_from
        self._install()

    def _install(self):
        bank = self
        model = self.model
        ln = model.ln
        od = model.out_down
        orig = self._orig_logits_from

        def logits_from(fused):
            lg = orig(fused)
            tokens = bank.active_tokens
            if tokens is None:
                return lg
            if not bank.adapters:
                return lg
            active = set((int(x) for x in tokens[0].tolist()))
            matched = [aid for aid in bank.adapters if aid in active]
            if not matched:
                return lg
            h = od(ln(fused))
            delta = None
            for aid in matched:
                down, up, gate = bank.adapters[aid]
                mask = (tokens == aid).any(dim=1).to(lg.dtype)
                d = torch.sigmoid(gate) * up(down(h))
                d = mask[:, None] * d
                delta = d if delta is None else delta + d
            return lg + delta
        model.logits_from = logits_from

    def add(self, concept_id):
        down = nn.Linear(self.D, self.rank, bias=False)
        up = nn.Linear(self.rank, self.V, bias=False)
        nn.init.zeros_(up.weight)
        gate = nn.Parameter(torch.tensor(0.0))
        self.adapters[int(concept_id)] = (down, up, gate)
        return [down.weight, up.weight, gate]

    def has(self, concept_id):
        return int(concept_id) in self.adapters

    def n_params(self):
        total = 0
        for down, up, gate in self.adapters.values():
            total += sum((p.numel() for p in down.parameters()))
            total += sum((p.numel() for p in up.parameters()))
            total += gate.numel()
        return total

    def restore(self):
        self.model.logits_from = self._orig_logits_from
        self.active_tokens = None

class ContinualLearner:

    def __init__(self, model, rank=16, lr=0.005, device='cpu'):
        self.model = model
        self.device = device
        self.lr = float(lr)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        self.bank = AdapterBank(model, rank=rank)
        self.optimizer = None
        self.history = []

    def inject(self, concept_id, samples, epochs=1, batch=32):
        concept_id = int(concept_id)
        params = self.bank.add(concept_id)
        self.optimizer = torch.optim.Adam(params, lr=self.lr)
        core = self.model
        orig_forward = core.forward
        losses = []
        for _ in range(int(epochs)):
            groups = {}
            for s in samples:
                groups.setdefault(len(s['ids']), []).append(s)
            order = sorted(groups.items())
            for _, g in order:
                for i in range(0, len(g), batch):
                    sub = g[i:i + batch]
                    ids = ids_from_samples(sub)
                    self.optimizer.zero_grad(set_to_none=True)
                    self.bank.active_tokens = ids
                    lg = orig_forward(ids, ordered=False)['logits'][:, -3, :]
                    tgt = torch.tensor([s['y'] + NUM_LO for s in sub])
                    loss = F.cross_entropy(lg.float(), tgt)
                    loss.backward()
                    self.optimizer.step()
                    losses.append(float(loss.detach()))
        self.bank.active_tokens = None
        rec = dict(concept_id=concept_id, n_samples=len(samples), n_adapter_params=sum((x.numel() for x in params)), loss_first=round(losses[0], 6) if losses else None, loss_last=round(losses[-1], 6) if losses else None, n_updates=len(losses))
        self.history.append(rec)
        return rec

    def eval_set(self, samples, batch=64):
        core = self.model
        core.eval()
        groups = {}
        for s in samples:
            groups.setdefault(len(s['ids']), []).append(s)
        correct = total = 0
        with torch.no_grad():
            for _, g in sorted(groups.items()):
                for i in range(0, len(g), batch):
                    sub = g[i:i + batch]
                    ids = ids_from_samples(sub)
                    self.bank.active_tokens = ids
                    lg = core.forward(ids, ordered=False)['logits'][:, -3, :]
                    tgt = torch.tensor([s['y'] for s in sub])
                    correct += int(round(match_from_logits(lg, tgt) * len(sub)))
                    total += len(sub)
        self.bank.active_tokens = None
        return dict(acc=correct / max(total, 1), correct=correct, n=total)

    def eval_all(self, corpus, names=('single', 'compo', 'tri', 'novel', 'novel_b2')):
        return {name: self.eval_set(corpus.eval[name]) for name in names}

    def n_adapter_params(self):
        return self.bank.n_params()
