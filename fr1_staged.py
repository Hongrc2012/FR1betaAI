import random
from fr1_spec import SEED, BASE_CONCEPTS, NOVEL_CONCEPTS, CONCEPT_ID
from fr1_spec_codec import CURRICULUM

def staged_stage0_stream(corpus, steps=None, batch=None, seed=None, levels=None):
    steps = int(steps or CURRICULUM['mechanism_steps0'])
    batch = int(batch or CURRICULUM['batch'])
    levels = levels or CURRICULUM['staged_levels']
    rng = random.Random(SEED if seed is None else int(seed))
    n_base = len(BASE_CONCEPTS)
    single = corpus.single_train
    pair = corpus.pair_train
    tri = corpus.tri_train
    l1_span = max(steps * (levels[0]['frac'][1] - levels[0]['frac'][0]), 1)
    out = []
    for step in range(steps):
        frac = step / max(steps, 1)
        lv = levels[-1]
        for candidate in levels:
            if candidate['frac'][0] <= frac < candidate['frac'][1]:
                lv = candidate
                break
        if lv['unlock_concepts']:
            k = min(n_base, 1 + int(step * n_base / (l1_span * 0.4)))
            unlocked = list(BASE_CONCEPTS[:k])
        else:
            unlocked = list(BASE_CONCEPTS)
        u = set(unlocked)
        pools = {'single': [s for s in single if s['ops'][0] in u], 'pair': [s for s in pair if all((o in u for o in s['ops']))], 'triple': [s for s in tri if all((o in u for o in s['ops']))]}
        w = lv['pool_weights']
        alloc = {p: int(batch * float(wt)) for p, wt in w.items() if wt > 0}
        alloc['single'] = alloc.get('single', 0) + (batch - sum(alloc.values()))
        chosen = []
        for p, n in alloc.items():
            pool = pools[p]
            if n > 0 and pool:
                chosen += [rng.choice(pool) for _ in range(n)]
        if len(chosen) < batch:
            chosen += [rng.choice(pools['single']) for _ in range(batch - len(chosen))]
        rng.shuffle(chosen)
        out.append(dict(step=step, level=levels.index(lv) + 1, level_name=lv['name'], unlocked=list(unlocked), pool_weights=dict(w), samples=chosen[:batch]))
    return out

def verify_staged_no_leakage(corpus, stream):
    held = {name: {s['key'] for s in corpus.eval[name]} for name in ('compo', 'tri', 'ood', 'ood_compo')}
    novel_ids = {CONCEPT_ID[c] for c in NOVEL_CONCEPTS}
    keys, depths, novel_hits = ([], {'single': 0, 'pair': 0, 'triple': 0}, 0)
    pair_keys = {s['key'] for s in corpus.pair_train}
    tri_keys = {s['key'] for s in corpus.tri_train}
    for st in stream:
        for s in st['samples']:
            keys.append(s['key'])
            if s['key'] in pair_keys:
                depths['pair'] += 1
            elif s['key'] in tri_keys:
                depths['triple'] += 1
            else:
                depths['single'] += 1
            novel_hits += int(bool(novel_ids & set(s['ids'])))
    ks = set(keys)
    checks = {'traincompo': len(ks & held['compo']), 'traintri': len(ks & held['tri']), 'trainood': len(ks & held['ood']), 'trainood_compo': len(ks & held['ood_compo']), 'train_novel_token_hits': novel_hits, 'train_sample_total': len(keys), 'depth_distribution': depths}
    return dict(checks=checks, passed=all((checks[k] == 0 for k in ('traincompo', 'traintri', 'trainood', 'trainood_compo', 'train_novel_token_hits'))), note='batch held-outtoken  tri/compo')
