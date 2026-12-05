import torch
from fr1_experiment import GROUP_PREFIXES, UNFREEZE_PHASES
IO_TUPLE = ('tok_low.', 'tok_up.', 'pos.', 'out_down.', 'ln.', 'head_bias')
HEAD_TUPLE = ('streams.', 'film.', 'cml.')

def dynamic_group_prefixes(n_layers):
    groups = dict(IO=IO_TUPLE)
    for i in range(int(n_layers)):
        groups['CELL' + str(i)] = ('core.cells.' + str(i) + '.',)
    for i in range(max(0, int(n_layers) - 1)):
        groups['INTER' + str(i)] = ('core.inters.' + str(i) + '.', 'core.lns.' + str(i) + '.')
    groups['HEAD'] = HEAD_TUPLE
    return groups

def probe_groups(model, group_prefixes):
    rows = {}
    unmatched = []
    for n, p in model.named_parameters():
        hits = [g for g, pres in group_prefixes.items() if any((n.startswith(pre) for pre in pres))]
        if len(hits) != 1:
            unmatched.append(dict(name=n, hits=hits))
            continue
        d = rows.setdefault(hits[0], dict(n_tensors=0, n_params=0))
        d['n_tensors'] += 1
        d['n_params'] += int(p.numel())
    n_total = sum((int(p.numel()) for p in model.parameters()))
    n_tensors_total = len(list(model.named_parameters()))
    covered = sum((v['n_params'] for v in rows.values()))
    return dict(groups={k: dict(n_tensors=v['n_tensors'], n_params=v['n_params']) for k, v in sorted(rows.items())}, group_count=len(rows), n_total=n_total, n_tensors_total=n_tensors_total, n_params_covered=covered, unmatched=unmatched, fully_covered=not unmatched and covered == n_total and (len(rows) == len(group_prefixes)))

class LayerwiseUnfreezer:

    def __init__(self, model, mode='staged', group_prefixes=None, phases=None, base_lr=0.003, lr_mode='ladder', optimizer='adam', total_steps=900):
        assert mode in ('staged', 'all', 'io_only')
        assert lr_mode in ('ladder', 'base')
        assert optimizer in ('adam', 'sgd')
        self.model = model
        self.mode = mode
        self.groups = dict(group_prefixes or GROUP_PREFIXES)
        self.phases = tuple(phases or UNFREEZE_PHASES)
        self.base_lr = float(base_lr)
        self.lr_mode = lr_mode
        self.optimizer_name = optimizer
        self.total_steps = int(total_steps)
        self.opt = None
        self.history = []
        cov = probe_groups(model, self.groups)
        if not cov['fully_covered']:
            raise RuntimeError(':' + str(cov['unmatched'][:5]))
        self.coverage = cov
        self.all_groups = tuple(sorted(self.groups.keys()))

    def lr_for(self, phase_idx):
        if self.lr_mode == 'base':
            return self.base_lr
        return float(self.phases[phase_idx]['lr'])

    def phase_index(self, step):
        if self.lr_mode == 'base':
            return 0
        acc = 0
        for i, p in enumerate(self.phases):
            acc += int(p['steps'])
            if step < acc:
                return i
        return len(self.phases) - 1

    def active_groups(self, phase_idx):
        if self.mode == 'all':
            return self.all_groups
        if self.mode == 'io_only':
            return ('IO',)
        out = []
        for p in self.phases[:phase_idx + 1]:
            for g in p['add']:
                if g not in out:
                    out.append(g)
        return tuple(out)

    def apply(self, phase_idx):
        if self.history and self.history[-1]['phase'] == phase_idx:
            return None
        active = set(self.active_groups(phase_idx))
        for n, p in self.model.named_parameters():
            hit = [g for g, pres in self.groups.items() if any((n.startswith(pre) for pre in pres))]
            p.requires_grad_(len(hit) == 1 and hit[0] in active)
        P = [p for p in self.model.parameters() if p.requires_grad]
        lr = self.lr_for(phase_idx)
        self.opt = torch.optim.Adam(P, lr=lr) if self.optimizer_name == 'adam' else torch.optim.SGD(P, lr=lr)
        n_trainable = sum((int(p.numel()) for p in P))
        n_total = sum((int(p.numel()) for p in self.model.parameters()))
        rec = dict(phase=phase_idx, phase_id=self.phases[phase_idx]['id'] if self.lr_mode == 'ladder' else 'base_whole_run', lr=lr, groups=sorted(active), n_tensors=len(P), n_trainable=n_trainable, n_total=n_total, trainable_frac=round(n_trainable / n_total, 6), optimizer_rebuilt=True, note='Adam m/v')
        self.history.append(rec)
        return rec

    def verify_ladder(self):
        if self.mode != 'staged':
            return dict(applicable=False, reason='staged')
        ns = [h['n_trainable'] for h in self.history]
        return dict(applicable=True, n_phases=len(ns), counts=ns, strictly_increasing=all((ns[i] < ns[i + 1] for i in range(len(ns) - 1))), final_full=bool(ns and ns[-1] == self.coverage['n_total']), lr_descending=all((self.history[i]['lr'] > self.history[i + 1]['lr'] for i in range(len(self.history) - 1))))

def simulate_schedule(model, group_prefixes=None, phases=None):
    groups = dict(group_prefixes or GROUP_PREFIXES)
    ph = tuple(phases or UNFREEZE_PHASES)
    cov = probe_groups(model, groups)
    u = LayerwiseUnfreezer(model, mode='staged', group_prefixes=groups, phases=ph, lr_mode='ladder')
    recs = []
    step = 0
    for i, p in enumerate(ph):
        r = u.apply(i)
        recs.append(dict(step_from=step, step_to=step + int(p['steps']) - 1, **{k: r[k] for k in ('phase_id', 'lr', 'groups', 'n_tensors', 'n_trainable', 'trainable_frac')}))
        step += int(p['steps'])
    return dict(coverage=cov, total_steps=step, ladder=u.verify_ladder(), phases=recs)

def selfcheck():
    from fr1_scale import instantiate
    from fr1_spec import SEED
    from fr1_experiment import GROUP_PREFIXES as SPEC_GROUPS
    torch.manual_seed(SEED)
    inst = instantiate('mechanism', seed=SEED)
    m = inst['model']
    dyn = dynamic_group_prefixes(4)
    assert set(dyn.keys()) == set(SPEC_GROUPS.keys())
    assert all((tuple(dyn[k]) == tuple(SPEC_GROUPS[k]) for k in dyn))
    cov = probe_groups(m, SPEC_GROUPS)
    assert cov['fully_covered']
    u = LayerwiseUnfreezer(m, mode='staged', base_lr=0.003, lr_mode='ladder')
    recs = []
    for i in range(4):
        recs.append(u.apply(i))
    lad = u.verify_ladder()
    assert lad['strictly_increasing'] and lad['final_full']
    assert lad['lr_descending']
    a = LayerwiseUnfreezer(m, mode='all', base_lr=0.003, lr_mode='ladder')
    ar = [a.apply(i) for i in range(4)]
    assert all((r['n_trainable'] == cov['n_total'] for r in ar if r))
    io = LayerwiseUnfreezer(m, mode='io_only', base_lr=0.003, lr_mode='base')
    ir = io.apply(0)
    assert ir['groups'] == ['IO']
    print('[unfreeze_f1 ]')
    print('=' + str(cov['group_count']) + '=' + str(cov['n_tensors_total']) + '=' + str(cov['fully_covered']))
    for r in recs:
        print('  ' + r['phase_id'].ljust(16) + ' lr=' + str(r['lr']) + '=' + str(len(r['groups'])) + '=' + str(r['n_trainable']) + '/' + str(r['n_total']) + ' (' + str(r['trainable_frac']) + ')')
    print('=' + str(lad['strictly_increasing']) + '=' + str(lad['final_full']) + 'lr =' + str(lad['lr_descending']))
    return dict(coverage=cov, ladder=lad)
