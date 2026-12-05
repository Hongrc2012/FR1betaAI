import torch
import torch.nn.functional as F
from fr1_spec import NUM_LO, NUM_HI
from fr1_input_prior import prior_vector
TIED_FORMULA = 'logits = h @ tok_low.weight.T + head_bias'

def digit_rows(model):
    return model.tok_low.weight[NUM_LO:NUM_HI]

def structure_reference(mode='thermometer', k=256, scale=0.1, device='cpu'):
    rows = [prior_vector(v, mode=mode, k=k, scale=scale) for v in range(NUM_HI - NUM_LO)]
    return torch.stack(rows).float().to(device)

def tied_geometry_penalty(model, ref):
    rows = digit_rows(model).float()
    r = ref.to(rows.device).float()
    a = rows - rows.mean(0, keepdim=True)
    b = r - r.mean(0, keepdim=True)
    ca = a @ a.T
    cb = b @ b.T
    return ((ca - cb) ** 2).mean()

def y_position_loss_dev5(model, ids, tau=None, ordered=False, geometry_lambda=0.0, ref=None):
    logits = model.forward(ids, tau=tau, ordered=ordered)['logits']
    ce = F.cross_entropy(logits[:, -3, :].float(), ids[:, -2])
    parts = dict(ce=float(ce.detach()), geometry=0.0)
    if geometry_lambda and ref is not None:
        g = tied_geometry_penalty(model, ref)
        parts['geometry'] = float(g.detach())
        return (ce + float(geometry_lambda) * g, parts)
    return (ce, parts)

def sep_logits(model, ids, ordered=False):
    return model.forward(ids, ordered=ordered)['logits'][:, -3, :]

def count_unseen_x(samples, threshold=48):
    return sum((1 for s in samples if int(s.get('x', -1)) >= threshold))

def tied_side_effect_probe(model, samples, before_rows=None):
    rows = digit_rows(model).detach().float()
    gram = rows @ rows.T
    out = dict(tied_formula=TIED_FORMULA, tied_embedding_acknowledged=True, n_samples=len(samples), n_unseen_x_input_forwards=count_unseen_x(samples), unseen_x_note='x[0,47] x[48,63]  token0', digit_row_shape=list(rows.shape), gram_trace=float(gram.trace()), gram_offdiag_std=float(gram[~torch.eye(gram.shape[0], dtype=torch.bool)].std()))
    if before_rows is not None:
        out['digit_row_max_abs_delta'] = float((rows - before_rows.to(rows.device).float()).abs().max())
        out['output_geometry_changed'] = bool(out['digit_row_max_abs_delta'] > 0)
        out['output_side_note'] = 'tied embedding'
    return out

def objective_formula(objective, geometry_lambda=0.0):
    if objective == 'ce+tied_geometry':
        return 'L = CE(logits[:, -3, :], ids[:, -2]) + ' + str(geometry_lambda) + '* mean((G_rows - G_ref)^2)G =  Gram'
    return 'L = CE(logits[:, -3, :], ids[:, -2])SEPy'
