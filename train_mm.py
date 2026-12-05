import argparse
import time
import torch
import torch.nn.functional as F
from fr1_mm import build

def encode_entity(code, value):
    dim = len(code) + len(value)
    if dim > 64:
        raise ValueError('entity too large')
    return torch.cat([torch.as_tensor(code, dtype=torch.float32), torch.as_tensor(value, dtype=torch.float32), torch.zeros(64 - dim)], dim=-1)

def make_vocab(n_entity, code_dim=6, seed=0):
    g = torch.Generator().manual_seed(int(seed))
    codes = torch.randn(n_entity + 16, code_dim, generator=g)
    codes = F.normalize(codes, dim=-1)
    values = torch.zeros(n_entity + 16, 8)
    rows = torch.arange(n_entity + 16) % 8
    values[torch.arange(n_entity + 16), rows] = 1.0
    return (codes, values)

def make_batch(codes, values, n_entity, batch=16, n_fact=4, missing=0.25, seed=0):
    g = torch.Generator().manual_seed(int(seed))
    text = torch.randint(4, 60, (batch, 2), generator=g)
    images = torch.zeros(batch, n_fact, 64)
    query_code = torch.zeros(batch, 6)
    answer = torch.zeros(batch, 8)
    suff = torch.zeros(batch)
    gate = torch.full((batch,), 2, dtype=torch.long)
    entity = torch.zeros(batch, dtype=torch.long)
    for i in range(batch):
        is_missing = bool(torch.rand(1, generator=g).item() < missing)
        q = int(torch.randint(0, n_entity, (1,), generator=g).item())
        text[i, 0] = q % 64
        if is_missing:
            q = n_entity + int(torch.randint(0, 16, (1,), generator=g).item())
            text[i, 0] = 60 + (q - n_entity) % 4
            entity[i] = 0
            for j in range(n_fact):
                e = int(torch.randint(0, n_entity, (1,), generator=g).item())
                images[i, j] = encode_entity(codes[e], values[e])
        else:
            entity[i] = q % 6
            images[i, 0] = encode_entity(codes[q], values[q])
            slots = torch.randperm(n_entity, generator=g)[:n_fact - 1]
            for j, e in enumerate(slots.tolist(), start=1):
                images[i, j] = encode_entity(codes[e], values[e])
            answer[i] = values[q]
            suff[i] = 1.0
            gate[i] = 0
        query_code[i] = codes[q]
    return dict(text=text, image=images, query_code=query_code, answer=answer, sufficiency=suff, gate=gate, entity=entity)

def batch_loss(model, batch, lam_suff=1.0, lam_gate=1.0, lam_entity=0.5):
    out = model.forward(text=batch['text'], image=batch['image'], entity=batch['query_code'])
    seen = batch['sufficiency'] > 0.5
    if seen.any():
        ans = F.mse_loss(out['answer'][seen], batch['answer'][seen])
    else:
        ans = out['answer'].sum() * 0.0
    suff = F.binary_cross_entropy(out['sufficiency'].clamp(1e-06, 1 - 1e-06), batch['sufficiency'])
    gate = F.cross_entropy(out['gate'], batch['gate'])
    ent = F.cross_entropy(out['entity'], batch['entity'])
    tool_target = torch.where(batch['gate'] == 2, torch.zeros_like(batch['gate']), torch.full_like(batch['gate'], 2))
    tool = F.cross_entropy(out['agent_tool'], tool_target)
    return ans + lam_suff * suff + lam_gate * gate + lam_entity * ent + 0.2 * tool

@torch.no_grad()
def evaluate(model, codes, values, n_entity, missing=0.25, seed=999):
    model.eval()
    batch = make_batch(codes, values, n_entity, batch=64, missing=missing, seed=seed)
    out = model.forward(text=batch['text'], image=batch['image'])
    seen = batch['sufficiency'] > 0.5
    pred = out['answer'].argmax(-1)
    tgt = batch['answer'].argmax(-1)
    acc = (pred[seen] == tgt[seen]).float().mean().item() if seen.any() else 0.0
    gate_acc = (out['gate'].argmax(-1) == batch['gate']).float().mean().item()
    suff_seen = float(out['sufficiency'][seen].mean()) if seen.any() else 0.0
    suff_missing = float(out['sufficiency'][~seen].mean()) if (~seen).any() else 0.0
    missing_rows = (~seen).nonzero().flatten()
    probe = model.reason(text=batch['text'][:1], image=batch['image'][:1], entity=batch['query_code'][:1], mode='deep')
    missing_probe = None
    if len(missing_rows) > 0:
        idx = int(missing_rows[0].item())
        missing_probe = model.reason(text=batch['text'][idx:idx + 1], image=batch['image'][idx:idx + 1], entity=batch['query_code'][idx:idx + 1], mode='deep')
    return dict(answer_acc=round(acc, 4), gate_acc=round(gate_acc, 4), suff_seen=round(suff_seen, 4), suff_missing=round(suff_missing, 4), final_decision=probe['final_decision'], missing_decision=missing_probe['final_decision'] if missing_probe else None, missing_agent=missing_probe['agent_call'] if missing_probe else None)

def train(epochs=200, lr=0.003, seed=0, device='cpu', verbose=True):
    torch.manual_seed(int(seed))
    codes, values = make_vocab(12, seed=seed)
    model, cfg = build(seed=seed, img_dim=64)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    n_entity = 12
    t0 = time.time()
    history = []
    for ep in range(int(epochs)):
        batch = make_batch(codes, values, n_entity, batch=24, missing=0.25, seed=seed * 100000 + ep)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = batch_loss(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (ep + 1) % max(1, epochs // 10) == 0 or ep == 0:
            rec = evaluate(model, codes, values, n_entity, seed=999)
            rec.update(epoch=ep + 1, loss=round(float(loss.item()), 5))
            history.append(rec)
            if verbose:
                print('epoch', ep + 1, 'loss', round(float(loss.item()), 5), 'acc', rec['answer_acc'], 'gate', rec['gate_acc'], 'suff', rec['suff_seen'], '/', rec['suff_missing'], 'miss_dec', rec['missing_decision'], flush=True)
    result = dict(epochs=int(epochs), params=model.param_count(), elapsed=round(time.time() - t0, 2), history=history, final=history[-1] if history else None)
    return (model, cfg, result)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='mm_trained.pt')
    args = ap.parse_args()
    model, cfg, result = train(epochs=args.epochs, lr=args.lr, seed=args.seed)
    model.save_checkpoint(args.out, meta={'result': result})
    print('saved', args.out, 'final', result['final'])
if __name__ == '__main__':
    main()
