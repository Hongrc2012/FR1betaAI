import random
import torch
from fr1_spec import NUM_LO, NUM_HI, SEED
from fr1_concepts import _logits_for_group, lookup_baseline
from fr1_codec_head import hybrid_match
from fr1_ood import build_expanded_ood
from fr1_probes import build_intermediate_2step, intermediate_baselines, build_analogy, analogy_baselines, isotonic_decode_compare
ANALOGY_SETS = ('analogy_base', 'analogy_novel')
PROBE_SETS = ('intermediate_2step',) + ANALOGY_SETS
MAIN_SETS = ('single', 'compo', 'tri', 'ood_single', 'ood_pair', 'ood_triple', 'ood_expanded')
ALL_SETS = MAIN_SETS + PROBE_SETS

def build_eval_bundle(corpus):
    exp = build_expanded_ood()
    inter = build_intermediate_2step()
    anal = build_analogy()
    bundle = {'single': corpus.eval['single'], 'compo': corpus.eval['compo'], 'tri': corpus.eval['tri'], 'ood_single': exp['ood_single'], 'ood_pair': exp['ood_pair'], 'ood_triple': exp['ood_triple'], 'ood_expanded': exp['ood_expanded'], 'intermediate_2step': inter['two_step'], 'analogy_base': anal['analogy_base'], 'analogy_novel': anal['analogy_novel']}
    assert len(bundle['ood_single']) == len(corpus.eval['ood']) == 96
    return bundle

def count_match(model, samples, device='cpu', tau=None, ordered=False, batch=64, cap=None):
    if cap and len(samples) > cap:
        rng = random.Random(SEED)
        samples = [samples[i] for i in sorted(rng.sample(range(len(samples)), int(cap)))]
    groups = {}
    for s in samples:
        groups.setdefault(len(s['prefix']), []).append(s)
    model.eval()
    ce_c = hy_c = total = 0
    with torch.no_grad():
        for _, group in sorted(groups.items()):
            for i in range(0, len(group), batch):
                sub = group[i:i + batch]
                lg = _logits_for_group(model, sub, device, tau, ordered)
                tgt = torch.tensor([s['y'] for s in sub], dtype=torch.long, device=device)
                pred_ce = lg[:, NUM_LO:NUM_HI].argmax(-1)
                ce_c += int((pred_ce == tgt).sum())
                hy_c += int(round(hybrid_match(lg, tgt) * len(sub)))
                total += len(sub)
    return dict(ce_correct=ce_c, hybrid_correct=hy_c, n=total, ce_acc=ce_c / max(total, 1), hybrid_acc=hy_c / max(total, 1))

def evaluate_bundle(model, corpus, device='cpu', ordered=False, batch=64, cap=None, include=ALL_SETS):
    bundle = build_eval_bundle(corpus)
    out = {}
    for name in include:
        out[name] = count_match(model, bundle[name], device=device, ordered=ordered, batch=batch, cap=cap)
    return out

def baselines_for_bundle(corpus):
    lb = lookup_baseline(corpus)
    inter = build_intermediate_2step()
    anal = build_analogy()
    return dict(random=1.0 / 64, lookup=lb, intermediate_2step=intermediate_baselines(inter), analogy_base=analogy_baselines(anal['analogy_base']), analogy_novel=analogy_baselines(anal['analogy_novel']), honesty='compo/tri/ood_compo  1/64')

def isotonic_from_logits(model, samples, device='cpu', ordered=False, batch=64):
    groups = {}
    for s in samples:
        groups.setdefault(len(s['prefix']), []).append(s)
    sep_chunks, ys_chunks = ([], [])
    model.eval()
    with torch.no_grad():
        for _, group in sorted(groups.items()):
            for i in range(0, len(group), batch):
                sub = group[i:i + batch]
                lg = _logits_for_group(model, sub, device, None, ordered)
                sep_chunks.append(lg[:, NUM_LO:NUM_HI].cpu())
                ys_chunks.append(torch.tensor([s['y'] for s in sub], dtype=torch.long))
    sep = torch.cat(sep_chunks, 0)
    ys = torch.cat(ys_chunks, 0)
    return isotonic_decode_compare(sep, ys)
