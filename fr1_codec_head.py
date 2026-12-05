import random
import torch
import torch.nn.functional as F
from fr1_spec import MOD, NUM_LO, NUM_HI, SEED, CURRICULUM as CURRICULUM2
from fr1_hybrid_codec import HybridCodec, WIDTH, UNARY_DIM, BASE, PLACE_OFFSET, PLACE_BITS
from fr1_concepts import _logits_for_group, match_from_logits
CODEC = HybridCodec()
ACTIVE_MASK = CODEC.active_mask()

def hybrid_targets(ys, device=None):
    ys = [int(v) % MOD for v in (ys.tolist() if torch.is_tensor(ys) else ys)]
    t = CODEC.encode_batch(ys)
    return t.to(device) if device is not None else t

def hybrid_loss_from_sep(sep_logits, ys, device=None):
    target = hybrid_targets(ys, device=sep_logits.device)
    mask = ACTIVE_MASK.to(sep_logits.device)
    bce = F.binary_cross_entropy_with_logits(sep_logits.float(), target, reduction='none')
    return (bce * mask).sum(-1).mean() / float(mask.sum().item())

@torch.no_grad()
def hybrid_decode_slice(sep_logits):
    b = torch.sigmoid(sep_logits.float()) > 0.5
    r = b[:, :UNARY_DIM].sum(-1).clamp(max=BASE - 1)
    q = torch.zeros(b.shape[0], dtype=torch.long, device=b.device)
    for i in range(PLACE_BITS):
        q = q + (b[:, PLACE_OFFSET + i].long() << i)
    return (q * BASE + r).clamp(0, MOD - 1).long()

def hybrid_match(lg, ys):
    pred = hybrid_decode_slice(lg[:, NUM_LO:NUM_HI])
    return float((pred == ys).float().mean())

def y_position_loss_hybrid(model, ids, tau=None, ordered=False):
    logits = model.forward(ids, tau=tau, ordered=ordered)['logits']
    sep = logits[:, -3, NUM_LO:NUM_HI]
    ys = ids[:, -2] - NUM_LO
    return hybrid_loss_from_sep(sep, ys)

def evaluate_dual(model, corpus, device='cpu', tau=None, ordered=False, cap=None, batch=64, include=None):
    include = include or CURRICULUM2.get('eval_include', ('single', 'compo', 'tri', 'ood', 'ood_compo', 'novel'))
    out = {}
    model.eval()
    for name in include:
        samples = corpus.eval[name]
        if cap and len(samples) > cap:
            rng = random.Random(SEED)
            samples = [samples[i] for i in sorted(rng.sample(range(len(samples)), int(cap)))]
        groups = {}
        for s in samples:
            groups.setdefault(len(s['prefix']), []).append(s)
        ce_c = hy_c = total = 0
        for _, group in sorted(groups.items()):
            for i in range(0, len(group), batch):
                sub = group[i:i + batch]
                lg = _logits_for_group(model, sub, device, tau, ordered)
                tgt = torch.tensor([s['y'] for s in sub], dtype=torch.long, device=device)
                ce_c += int(round(match_from_logits(lg, tgt) * len(sub)))
                hy_c += int(round(hybrid_match(lg, tgt) * len(sub)))
                total += len(sub)
        out[name] = dict(ce=ce_c / max(total, 1), hybrid=hy_c / max(total, 1), n=total)
    return out

def acc_maps(dual, main_decode):
    other = 'ce' if main_decode == 'hybrid' else 'hybrid'
    main = {k: round(v[main_decode], 6) for k, v in dual.items()}
    cross = {k: round(v[other], 6) for k, v in dual.items()}
    sizes = {k: v['n'] for k, v in dual.items()}
    return (main, cross, sizes)

def verify_hybrid_head():
    ys = torch.tensor([0, 1, 7, 15, 31, 32, 33, 48, 63])
    target = hybrid_targets(ys)
    sep = torch.where(target > 0.5, torch.full_like(target, 8.0), torch.full_like(target, -8.0))
    lg = torch.zeros(len(ys), 120)
    lg[:, NUM_LO:NUM_HI] = sep
    hy = hybrid_decode_slice(lg[:, NUM_LO:NUM_HI])
    official = [CODEC.decode_value(target[i]) for i in range(len(ys))]
    ce = lg[:, NUM_LO:NUM_HI].argmax(-1)
    return dict(n=len(ys), decode_matches_official=bool((hy == torch.tensor(official)).all()), hybrid_oracle_acc=float((hy == ys).float().mean()), ce_acc_on_hybrid_logits=float((ce == ys).float().mean()), decodings_differ=bool((ce != hy).any()), active_bits=int(ACTIVE_MASK.sum().item()), unused_bits=int(WIDTH - ACTIVE_MASK.sum().item()), passed=bool((hy == ys).all() and (hy == torch.tensor(official)).all() and (ce != hy).any() and (ACTIVE_MASK.sum().item() == 37)), note='oracle hybrid logits  hybrid acc=1.0  decode_valueCE argmax  logits')

def verify_full_range_roundtrip():
    ys = torch.arange(MOD)
    t = hybrid_targets(ys)
    sep = torch.where(t > 0.5, torch.full_like(t, 8.0), torch.full_like(t, -8.0))
    pred = hybrid_decode_slice(sep)
    return dict(tested=MOD, mismatches=int((pred != ys).sum()), lossless=bool((pred == ys).all()), note='MOD=64  (q,r)')

def verify_loss_position(model, corpus, seed=0):
    from fr1_concepts import ids_from_samples
    groups = {}
    for s in corpus.single_train[:4] + corpus.pair_train[:4]:
        groups.setdefault(len(s['ids']), []).append(s)
    model.eval()
    max_diff = 0.0
    with torch.no_grad():
        for g in groups.values():
            full = ids_from_samples(g)
            pref = torch.tensor([s['prefix'] for s in g], dtype=torch.long)
            od = bool(CURRICULUM2['train_ordered'])
            a = model.forward(full, ordered=od)['logits'][:, -3, NUM_LO:NUM_HI]
            b = model.forward(pref, ordered=od)['logits'][:, -1, NUM_LO:NUM_HI]
            max_diff = max(max_diff, float((a - b).abs().max()))
    return dict(max_logit_diff=max_diff, aligned=max_diff < 1e-05, note='hybrid  full[:, -3] ==  prefix[:, -1]  slice')
