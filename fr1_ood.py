from collections import defaultdict
from fr1_spec import OOD_X, BASE_CONCEPTS, HELD_OUT_PAIRS, HELD_OUT_TRIPLES, MOD
from fr1_concepts import make_sample
from fr1_stats import wilson

def build_expanded_ood():
    subsets = {'ood_single': [make_sample(x, (c,)) for c in BASE_CONCEPTS for x in OOD_X], 'ood_pair': [make_sample(x, p) for p in HELD_OUT_PAIRS for x in OOD_X], 'ood_triple': [make_sample(x, t) for t in HELD_OUT_TRIPLES for x in OOD_X]}
    subsets['ood_expanded'] = subsets['ood_single'] + subsets['ood_pair'] + subsets['ood_triple']
    return subsets

def verify_zero_leakage(corpus, subsets):
    train_keys = {s['key'] for s in corpus.single_train + corpus.pair_train + corpus.tri_train}
    ood_set = set(OOD_X)
    out = {}
    for name, samples in subsets.items():
        keys = {s['key'] for s in samples}
        out[name] = dict(n=len(samples), train_intersection=len(keys & train_keys), all_x_unseen=all((s['x'] in ood_set for s in samples)), all_y_in_range=all((0 <= s['y'] < MOD for s in samples)))
    return dict(checks=out, passed=all((v['train_intersection'] == 0 and v['all_x_unseen'] and v['all_y_in_range'] for v in out.values())), note='key  =0x y[0,64)')

def by_concept_report(match_fn, subsets):
    groups = defaultdict(list)
    for s in subsets['ood_single']:
        groups[s['ops'][0]].append(s)
    rows = {}
    for c in BASE_CONCEPTS:
        r = match_fn(groups[c])
        correct = int(r.get('correct', r.get('ce_correct', 0)))
        n = int(r.get('n', len(groups[c])))
        ci = wilson(correct, n)
        ys = [int(s['y']) for s in groups[c]]
        rows[c] = dict(correct=correct, n=n, acc=round(correct / max(n, 1), 6), ci=[round(ci[0], 6), round(ci[1], 6)], y_range=[min(ys), max(ys)] if ys else [0, 0])
    return dict(rows=rows, halve_note='HALVE HALVE(48..63)[24,31]y   ood', honesty='')
