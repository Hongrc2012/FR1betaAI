import random
import torch
from fr1_spec import MOD, NUM_LO, NUM_HI, SEP_ID, PAD_ID, BOS_ID, EOS_ID, VOCAB_SIZE, CONCEPT_ID, BASE_CONCEPTS, NOVEL_CONCEPTS, TRAIN_X, OOD_X, TRAINED_PAIRS, HELD_OUT_PAIRS, TRAINED_TRIPLES, HELD_OUT_TRIPLES, apply_concepts, RANDOM_BASELINE, CURRICULUM, SEED
DIGIT_IDS = list(range(NUM_LO, NUM_HI))
NOVEL_B = 'NEG'
NOVEL_B2 = 'ROT1'

def init_structured_digits(model, mode='thermo', scale=0.1):
    with torch.no_grad():
        w = model.tok_low.weight
        k = w.shape[1]
        for v in range(MOD):
            row = w[NUM_LO + v]
            row.zero_()
            if mode == 'thermo':
                for i in range(min(MOD, k)):
                    row[i] = scale if v >= i else 0.0
            elif mode == 'onehot':
                row[v % k] = scale
            else:
                raise ValueError(f': {mode}')
    return dict(mode=mode, scale=scale, n_digits=MOD, embed_dim=k, note='seed=0')

def verify_digit_encoding(model):
    w = model.tok_low.weight.detach()
    counts = [int((w[NUM_LO + v][:MOD] > 0).sum()) for v in range(MOD)]
    return dict(counts_head=counts[:5], counts_tail=counts[-3:], monotone=all((counts[i] <= counts[i + 1] for i in range(MOD - 1))), equals_value=all((counts[v] == v + 1 for v in range(MOD))), installed=all((counts[v] == v + 1 for v in range(MOD))))

def make_sample(x, ops):
    ops = tuple(ops)
    y = apply_concepts(x, ops)
    prefix = [BOS_ID, NUM_LO + x] + [CONCEPT_ID[o] for o in ops] + [SEP_ID]
    ids = prefix + [NUM_LO + y, EOS_ID]
    return dict(x=int(x), ops=ops, y=int(y), key=(int(x), ops), prefix=prefix, ids=ids)

def _grid(xs, op_lists):
    return [make_sample(x, ops) for ops in op_lists for x in xs]

def _pairs(xs, pairs):
    return [make_sample(x, p) for p in pairs for x in xs]

def _singles(xs, concepts):
    return [make_sample(x, (c,)) for c in concepts for x in xs]

class ConceptCorpus:

    def __init__(self, seed=SEED):
        self.seed = int(seed)
        self.single_train = _singles(TRAIN_X, BASE_CONCEPTS)
        self.pair_train = _pairs(TRAIN_X, TRAINED_PAIRS)
        self.tri_train = _grid(TRAIN_X, TRAINED_TRIPLES)
        self.novel_train = _singles(TRAIN_X, NOVEL_CONCEPTS)
        self.novel_pairs = [make_sample(x, (NOVEL_B, c)) for c in BASE_CONCEPTS for x in TRAIN_X]
        self.eval = {'single': list(self.single_train), 'compo': _pairs(TRAIN_X, HELD_OUT_PAIRS), 'tri': _grid(TRAIN_X, HELD_OUT_TRIPLES), 'ood': _singles(OOD_X, BASE_CONCEPTS), 'ood_compo': _pairs(OOD_X, HELD_OUT_PAIRS[:6]), 'novel': _singles(TRAIN_X, (NOVEL_B,)), 'novel_b2': _singles(TRAIN_X, (NOVEL_B2,))}
        self._leakage_check()

    def _leakage_check(self):
        train_keys = {s['key'] for s in self.single_train + self.pair_train + self.tri_train}
        novel_keys = {s['key'] for s in self.novel_train + self.novel_pairs}
        checks = {}
        for name in ('compo', 'tri', 'ood', 'ood_compo'):
            ek = {s['key'] for s in self.eval[name]}
            checks[f'train{name}'] = len(train_keys & ek)
        checks['stage0_novel_overlap'] = len(train_keys & novel_keys)
        novel_ids = {CONCEPT_ID[c] for c in NOVEL_CONCEPTS}
        checks['stage0_novel_token_hits'] = sum((1 for s in self.single_train + self.pair_train + self.tri_train if novel_ids & set(s['ids'])))
        self.leakage = checks
        assert all((v == 0 for v in checks.values())), f': {checks}'
        return checks

    def stage0_stream(self, steps=None, batch=None, seed=None):
        steps = int(steps or CURRICULUM['stage0_steps_mechanism'])
        batch = int(batch or CURRICULUM['batch'])
        rng = random.Random(self.seed if seed is None else int(seed))
        n_base = len(BASE_CONCEPTS)
        out = []
        for step in range(steps):
            k = min(n_base, 1 + int(step * n_base / max(steps * 0.4, 1)))
            unlocked = list(BASE_CONCEPTS[:k])
            pool = [s for s in self.single_train if s['ops'][0] in unlocked]
            chosen = [rng.choice(pool) for _ in range(batch)]
            out.append(dict(step=step, unlocked=list(unlocked), samples=chosen))
        return out

    def stage1_stream(self, steps=None, batch=None, novel=NOVEL_B, seed=None, include_pairs=False):
        steps = int(steps or CURRICULUM['stage1_steps_mechanism'])
        batch = int(batch or CURRICULUM['batch'])
        rng = random.Random(self.seed if seed is None else int(seed))
        pool = [s for s in self.novel_train if s['ops'] == (novel,)]
        if include_pairs and novel == NOVEL_B:
            pool = pool + self.novel_pairs
        out = []
        for step in range(steps):
            out.append(dict(step=step, novel=novel, include_pairs=bool(include_pairs), samples=[rng.choice(pool) for _ in range(batch)]))
        return out

    def replay_pool(self, per_concept=None):
        per = int(per_concept or CURRICULUM['replay_per_concept'])
        pool = []
        for c in BASE_CONCEPTS:
            xs = list(TRAIN_X)
            pick = [xs[round(i * (len(xs) - 1) / max(per - 1, 1))] for i in range(per)]
            pool += [make_sample(x, (c,)) for x in dict.fromkeys(pick)]
        for p in TRAINED_PAIRS[:6]:
            pool.append(make_sample(TRAIN_X[len(TRAIN_X) // 2], p))
        return pool

    def ewc_sample_pool(self, n=None):
        n = int(n or CURRICULUM['ewc_fisher_samples'])
        rng = random.Random(self.seed)
        all0 = self.single_train + self.pair_train
        return [rng.choice(all0) for _ in range(n)]

    def report(self):
        return dict(n_single_train=len(self.single_train), n_pair_train=len(self.pair_train), n_tri_train=len(self.tri_train), n_novel_train=len(self.novel_train), eval_sizes={k: len(v) for k, v in self.eval.items()}, leakage=self.leakage, random_baseline=RANDOM_BASELINE, vocab_size=VOCAB_SIZE, stage0_pool=CURRICULUM['stage0_pool'], stage0_pool_note=CURRICULUM['stage0_pool_note'], digit_encoding=CURRICULUM['digit_encoding'], honesty='10M token  /  BPE')

def _pad_batch(samples, pad_left=False):
    return torch.tensor([s['prefix'] for s in samples], dtype=torch.long)

@torch.no_grad()
def _logits_for_group(model, group, device, tau, ordered):
    ids = _pad_batch(group).to(device)
    with torch.no_grad():
        out = model.forward(ids, tau=tau, ordered=ordered)
    return out['logits'][:, -1, :]

def match_from_logits(lg, ys):
    pred = lg[:, NUM_LO:NUM_HI].argmax(-1)
    return float((pred == ys).float().mean())

def verify_exact_match_space():
    ys = torch.tensor([0, 7, 31, 63, 48, 15])
    lg = torch.zeros(len(ys), VOCAB_SIZE)
    for i, y in enumerate(ys):
        lg[i, NUM_LO + int(y)] = 5.0
    acc = match_from_logits(lg, ys)
    return dict(acc=acc, passed=acc == 1.0, note='oracle logits  acc 1.0 pred()  tgt()')

def exact_match(model, samples, device='cpu', tau=None, ordered=False, batch=64, cap=None):
    if cap and len(samples) > cap:
        rng = random.Random(SEED)
        samples = [samples[i] for i in sorted(rng.sample(range(len(samples)), int(cap)))]
    groups = {}
    for s in samples:
        groups.setdefault(len(s['prefix']), []).append(s)
    model.eval()
    correct = total = 0
    for _, group in sorted(groups.items()):
        for i in range(0, len(group), batch):
            sub = group[i:i + batch]
            lg = _logits_for_group(model, sub, device, tau, ordered)
            tgt = torch.tensor([s['y'] for s in sub], dtype=torch.long, device=device)
            acc = match_from_logits(lg, tgt)
            correct += int(round(acc * len(sub)))
            total += len(sub)
    return dict(acc=correct / max(total, 1), correct=correct, n=total)

def evaluate_all(model, corpus, device='cpu', tau=None, ordered=False, cap=None, batch=64, include=('single', 'compo', 'tri', 'ood', 'ood_compo', 'novel')):
    out = {}
    for name in include:
        out[name] = exact_match(model, corpus.eval[name], device=device, tau=tau, ordered=ordered, batch=batch, cap=cap)
    return out

def lookup_baseline(corpus):
    out = {}
    for name in ('compo', 'tri', 'ood_compo'):
        c = n = 0
        for s in corpus.eval[name]:
            guess = apply_concepts(s['x'], s['ops'][:1])
            c += int(guess == s['y'])
            n += 1
        out[name] = dict(acc=c / max(n, 1), n=n)
    return dict(per_set=out, random_baseline=RANDOM_BASELINE, note='held-out/1/64')

def ids_from_samples(samples):
    T = max((len(s['ids']) for s in samples))
    ids = torch.full((len(samples), T), PAD_ID, dtype=torch.long)
    for i, s in enumerate(samples):
        ids[i, :len(s['ids'])] = torch.tensor(s['ids'], dtype=torch.long)
    return ids
