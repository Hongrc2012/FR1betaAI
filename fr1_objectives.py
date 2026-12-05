import torch
import torch.nn.functional as F
from fr1_spec import MOD, OOD_X
from fr1_objectives_base import digit_rows, tied_geometry_penalty, tied_side_effect_probe, objective_formula as objective_formula_dev5
TIED_FORMULA = 'logits = h @ tok_low.weight.T + head_bias'
SEEN_HI = 48
UNSEEN_LO = 48
UNSEEN_HI = 64
PAIR_MOD = 16

def pair_indices():
    return [v & PAIR_MOD - 1 for v in range(UNSEEN_LO, UNSEEN_HI)]

def snapshot_digit_rows(model):
    return digit_rows(model).detach().clone().float()

def tied_cross_anchor(model, w0):
    rows = digit_rows(model).float()
    base = w0.to(rows.device).float()
    d = rows - base
    idx = torch.tensor(pair_indices(), dtype=torch.long, device=rows.device)
    unseen = d[UNSEEN_LO:UNSEEN_HI]
    anchor = d[idx]
    return ((unseen - anchor) ** 2).mean()

def offset_diagnostics(model, w0):
    rows = digit_rows(model).detach().float()
    base = w0.to(rows.device).float()
    d = rows - base
    idx = torch.tensor(pair_indices(), dtype=torch.long, device=rows.device)
    seen = d[:SEEN_HI]
    unseen = d[UNSEEN_LO:UNSEEN_HI]
    anchor = d[idx]
    return dict(seen_offset_rms=float(seen.pow(2).mean().sqrt()), unseen_offset_rms=float(unseen.pow(2).mean().sqrt()), paired_seen_offset_rms=float(anchor.pow(2).mean().sqrt()), cross_gap_rms=float((unseen - anchor).pow(2).mean().sqrt()), pair_indices=pair_indices(), pair_rule='pair(v) = v & 15', unseen_rows=list(range(UNSEEN_LO, UNSEEN_HI)), unseen_x=OOD_X, digit_row_max_abs_delta=float(d.abs().max()))

def y_position_loss_f1(model, ids, tau=None, ordered=False, objective='ce', lam=0.0, w0=None, ref=None):
    logits = model.forward(ids, tau=tau, ordered=ordered)['logits']
    ce = F.cross_entropy(logits[:, -3, :].float(), ids[:, -2])
    parts = dict(ce=float(ce.detach()), cross=0.0, geometry=0.0)
    if objective == 'ce':
        return (ce, parts)
    if objective == 'ce+tied_cross':
        if w0 is None:
            raise ValueError('ce+tied_cross  w0')
        g = tied_cross_anchor(model, w0)
        parts['cross'] = float(g.detach())
        return (ce + float(lam) * g, parts)
    if objective == 'ce+tied_geometry':
        if ref is None:
            raise ValueError('ce+tied_geometry  ref')
        g = tied_geometry_penalty(model, ref)
        parts['geometry'] = float(g.detach())
        return (ce + float(lam) * g, parts)
    raise ValueError(':' + str(objective))

def objective_formula_f1(objective, lam=0.0):
    if objective == 'ce+tied_cross':
        return 'L = CE(logits[:, -3, :], ids[:, -2]) + ' + str(lam) + '* mean_{v[48,63]} ||_v - _{v&15}||_v = W[NUM_LO+v] -W0[NUM_LO+v]W0  init_structured_digitstied embedding  seen/unseen'
    if objective == 'ce+tied_geometry':
        return objective_formula_dev5('ce+tied_geometry', lam)
    return objective_formula_dev5('ce')

def tied_side_effect_probe_f1(model, samples, before_rows, w0, ref, objective='ce', lam=0.0):
    out = tied_side_effect_probe(model, samples, before_rows)
    out.update(offset_diagnostics(model, w0))
    out['gram_term'] = float(tied_geometry_penalty(model, ref).detach()) if ref is not None else None
    out['cross_term'] = float(tied_cross_anchor(model, w0).detach())
    out['objective'] = objective
    out['cross_lambda_applied'] = float(lam) if objective == 'ce+tied_cross' else 0.0
    out['cross_absorbed_in_objective'] = bool(objective == 'ce+tied_cross' and lam > 0)
    out['tied_cross_note'] = 'W+'
    return out

def selfcheck():
    from fr1_scale import instantiate
    from fr1_concepts import ConceptCorpus, init_structured_digits
    from fr1_spec import SEED
    torch.manual_seed(SEED)
    inst = instantiate('mechanism', seed=SEED)
    m = inst['model']
    init_structured_digits(m, mode='thermo', scale=0.1)
    w0 = snapshot_digit_rows(m)
    corpus = ConceptCorpus(seed=SEED)
    from fr1_concepts import ids_from_samples
    ids = ids_from_samples(corpus.single_train[:8]).to('cpu')
    assert pair_indices() == list(range(16))
    assert w0.shape[0] == MOD
    g0 = float(tied_cross_anchor(m, w0).detach())
    l0, p0 = y_position_loss_f1(m, ids, objective='ce+tied_cross', lam=0.03, w0=w0)
    assert g0 == 0.0 and p0['cross'] == 0.0
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    opt.zero_grad()
    l0.backward()
    opt.step()
    g1 = float(tied_cross_anchor(m, w0).detach())
    l1, p1 = y_position_loss_f1(m, ids, objective='ce+tied_cross', lam=0.03, w0=w0)
    l0v, l1v = (float(l0.detach()), float(l1.detach()))
    assert g1 > 0.0
    assert abs(l1v - l0v - (p1['ce'] - p0['ce'] + 0.03 * g1)) < 1e-05
    d = offset_diagnostics(m, w0)
    assert d['digit_row_max_abs_delta'] > 0.0
    print('[objectives_f1 ]')
    print('  pair_indices=' + str(pair_indices()[:4]) + '')
    print('  L_cross(init)=' + str(g0) + 'L_cross(after 1 step)=' + format(g1, '.8f'))
    print('  CE=' + format(p0['ce'], '.6f') + '' + format(p1['ce'], '.6f') + '| L_cross=' + format(0.03 * g1, '.8f'))
    print('cross_gap_rms=' + format(d['cross_gap_rms'], '.8f'))
    print('  seen/unseen offset rms=' + format(d['seen_offset_rms'], '.8f') + '/' + format(d['unseen_offset_rms'], '.8f'))
    return dict(l_cross_init=g0, l_cross_after=g1, ce_init=p0['ce'], ce_after=p1['ce'], diagnostics=d)
