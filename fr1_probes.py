import torch
from fr1_spec import MOD, NUM_LO, BOS_ID, SEP_ID, EOS_ID, BASE_CONCEPTS, NOVEL_CONCEPTS, TRAIN_X, OOD_X, HELD_OUT_TRIPLES, CONCEPT_ID, CONCEPT_ID0, apply_concepts, RANDOM_BASELINE
from fr1_hybrid_codec import UNARY_DIM, BASE, PLACE_OFFSET, PLACE_BITS

def _seq_sample(prefix, y):
    return dict(prefix=prefix, ids=prefix + [NUM_LO + y, EOS_ID], y=int(y) % MOD)

def build_intermediate_2step():
    two, full = ([], [])
    for ops in HELD_OUT_TRIPLES:
        for x in TRAIN_X:
            y1 = apply_concepts(x, ops[:2])
            y3 = apply_concepts(x, ops)
            pref2 = [BOS_ID, NUM_LO + x, CONCEPT_ID[ops[0]], CONCEPT_ID[ops[1]], SEP_ID]
            two.append(dict(**_seq_sample(pref2, y1), x=int(x), ops=ops[:2], key=(int(x), ops[:2])))
            full.append(dict(y=int(y3), y1=int(y1), ops=ops, x=int(x)))
    return dict(two_step=two, full_meta=full, n=len(two), n_triples=len(HELD_OUT_TRIPLES), note='(x,op1,op2,op3) 2 y13 y32-step 2 2-step  tri')

def intermediate_baselines(data):
    n = len(data['two_step'])
    c_copy = c_first = 0
    for s in data['two_step']:
        c_copy += int(s['x'] == s['y'])
        c_first += int(apply_concepts(s['x'], s['ops'][:1]) == s['y'])
    return dict(random=RANDOM_BASELINE, copy_x=round(c_copy / max(n, 1), 6), first_op_only=round(c_first / max(n, 1), 6), n=n, note='2-step  2')

def _analogy_sample(op, a, c):
    b = apply_concepts(a, (op,))
    y = apply_concepts(c, (op,))
    prefix = [BOS_ID, NUM_LO + a, NUM_LO + b, NUM_LO + c, SEP_ID]
    return dict(**_seq_sample(prefix, y), a=int(a), b=int(b), c=int(c), op=op, key=(op, int(a), int(c)))

def build_analogy():
    base, novel = ([], [])
    for op in BASE_CONCEPTS:
        for a in TRAIN_X[::3]:
            for c in OOD_X:
                base.append(_analogy_sample(op, a, c))
    for op in NOVEL_CONCEPTS:
        for a in TRAIN_X[::3]:
            for c in OOD_X:
                novel.append(_analogy_sample(op, a, c))
    return dict(analogy_base=base, analogy_novel=novel, n_base=len(base), n_novel=len(novel), base_ops=list(BASE_CONCEPTS), novel_ops=list(NOVEL_CONCEPTS), note='op  (ab)  cbase=novel=')

def analogy_baselines(samples):
    n = len(samples)
    c_copy = sum((int(s['b'] == s['y']) for s in samples))
    c_copy_c = sum((int(s['c'] == s['y']) for s in samples))
    return dict(random=RANDOM_BASELINE, copy_b=round(c_copy / max(n, 1), 6), copy_c=round(c_copy_c / max(n, 1), 6), structural_oracle=1.0, n=n, note='copy_b=()copy_c=querystructural_oracle= op (=1.0)copy')

def analogy_zero_leakage(analogy):
    novel_ids = {CONCEPT_ID[c] for c in NOVEL_CONCEPTS}
    out = {}
    for name in ('analogy_base', 'analogy_novel'):
        ss = analogy[name]
        concept_leak = sum((1 for s in ss if any((CONCEPT_ID0 <= t for t in s['prefix']))))
        novel_leak = sum((1 for s in ss if any((t in novel_ids for t in s['prefix']))))
        out[name] = dict(n=len(ss), concept_token_in_prefix=concept_leak, novel_token_in_prefix=novel_leak, all_c_unseen=all((s['c'] in OOD_X for s in ss)), all_a_train=all((s['a'] in TRAIN_X for s in ss)), all_y_in_range=all((0 <= s['y'] < MOD for s in ss)), keys_unique=len({s['key'] for s in ss}) == len(ss))
    return dict(checks=out, passed=all((v['concept_token_in_prefix'] == 0 and v['novel_token_in_prefix'] == 0 and v['all_c_unseen'] and v['all_a_train'] and v['all_y_in_range'] and v['keys_unique'] for v in out.values())), note='token tokena  / c  / key')

def _hybrid_decode_naive(sep_logits):
    b = torch.sigmoid(sep_logits.float()) > 0.5
    r = b[:, :UNARY_DIM].sum(-1).clamp(max=BASE - 1)
    q = torch.zeros(b.shape[0], dtype=torch.long, device=b.device)
    for i in range(PLACE_BITS):
        q = q + (b[:, PLACE_OFFSET + i].long() << i)
    return (q * BASE + r).clamp(0, MOD - 1).long()

def _hybrid_decode_isotonic(sep_logits):
    p = torch.sigmoid(sep_logits.float())
    unary = p[:, :UNARY_DIM]
    s = 2 * unary - 1
    prefix = torch.cumsum(s, dim=1)
    total = prefix[:, -1:]
    score = 2 * prefix - total
    r = (score.argmax(dim=1) + 1).clamp(max=BASE - 1)
    r = torch.where(total.squeeze(1) < 0, torch.zeros_like(r), r)
    bq = p[:, PLACE_OFFSET:PLACE_OFFSET + PLACE_BITS] > 0.5
    q = torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
    for i in range(PLACE_BITS):
        q = q + (bq[:, i].long() << i)
    return (q * BASE + r).clamp(0, MOD - 1).long()

def _mono_violation_rate(sep_logits):
    b = (torch.sigmoid(sep_logits.float()) > 0.5)[:, :UNARY_DIM]
    bad = 0
    for row in b:
        seen_zero = False
        v = False
        for bit in row.tolist():
            if not bit:
                seen_zero = True
            elif seen_zero:
                v = True
                break
        bad += int(v)
    return bad / max(b.shape[0], 1)

def isotonic_decode_compare(sep_logits, ys):
    ys = torch.as_tensor(ys, dtype=torch.long, device=sep_logits.device)
    naive = _hybrid_decode_naive(sep_logits)
    iso = _hybrid_decode_isotonic(sep_logits)
    a_naive = float((naive == ys).float().mean())
    a_iso = float((iso == ys).float().mean())
    mv = _mono_violation_rate(sep_logits)
    changed = int((naive != iso).sum())
    return dict(n=len(ys), mono_prefix_violation_rate=round(mv, 6), naive_decode_acc=round(a_naive, 6), isotonic_decode_acc=round(a_iso, 6), acc_gain=round(a_iso - a_naive, 6), n_decode_changed=changed, isotonic_removes_violations=True, note='isotonic 0  1/', honesty='ood')

def synthetic_isotonic_demo(seed=0, n=256):
    g = torch.Generator().manual_seed(seed)
    ys = torch.randint(0, MOD, (n,), generator=g)
    from fr1_hybrid_codec import HybridCodec
    codec = HybridCodec()
    t = codec.encode_batch(ys.tolist())
    lg = torch.where(t > 0.5, torch.full_like(t, 4.0), torch.full_like(t, -4.0))
    flip = torch.rand(n, UNARY_DIM, generator=g) < 0.06
    lg[:, :UNARY_DIM] = torch.where(flip, -lg[:, :UNARY_DIM], lg[:, :UNARY_DIM])
    return isotonic_decode_compare(lg, ys)
