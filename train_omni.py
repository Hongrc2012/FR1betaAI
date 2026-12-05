import argparse
import json
import os
import random
import torch
from fr1_omni import build
from omni_data import OmniDataset, collate, make_tokenizer

def make_model(tokenizer, device='cpu', **overrides):
    return build(seed=overrides.pop('seed', 0), device=device, tokenizer=tokenizer, vocab_size=tokenizer.vocab_size, **overrides)[0]

def accuracy(model, batch):
    out = model.forward(batch['ids'], batch['image'], batch['audio'], batch.get('labels'))
    lg = out['logits'][:, :-1].reshape(-1, model.cfg['vocab_size'])
    tgt = out['labels'][:, 1:].reshape(-1)
    mask = tgt != -100
    if not mask.any():
        return 0.0
    pred = lg.argmax(-1)[mask]
    return float((pred == tgt[mask]).float().mean())

def train(tokenizer=None, epochs=40, batch_size=16, lr=0.003, n=160, seed=0, device='cpu', verbose=True, **model_kw):
    tok = tokenizer if tokenizer is not None else make_tokenizer(seed=seed)
    model = make_model(tok, device=device, seed=seed, **model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    ds = OmniDataset(tok, n=n, seed=seed)
    rng = random.Random(seed + 1)
    history = []
    for ep in range(int(epochs)):
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        total, Hit, nb = (0.0, 0.0, 0)
        for s in range(0, len(idx), int(batch_size)):
            sub = [ds[idx[k]] for k in range(s, min(s + batch_size, len(idx)))]
            batch = collate(sub)
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            opt.zero_grad()
            loss = model.loss(batch['ids'], batch['image'], batch['audio'], batch['labels'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            Hit += accuracy(model, batch)
            nb += 1
        rec = dict(epoch=ep, loss=round(total / max(1, nb), 5), acc=round(Hit / max(1, nb), 5))
        history.append(rec)
        if verbose and (ep % 5 == 0 or ep == int(epochs) - 1):
            print('ep', ep, 'loss', rec['loss'], 'acc', rec['acc'], flush=True)
    return dict(model=model, tokenizer=tok, history=history, final=history[-1])

def evaluate(model, tokenizer, n=60, seed=999, device='cpu'):
    ds = OmniDataset(tokenizer, n=n, seed=seed)
    loader = [collate([ds[i]]) for i in range(len(ds))]
    acc, suff = (0.0, [])
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        acc += accuracy(model, batch)
        out = model.forward(batch['ids'], batch['image'], batch['audio'], batch.get('labels'))
        m = out['mask']
        suff.append(float(out['sufficiency'][m].mean().detach()))
    return dict(answer_acc=round(acc / max(1, len(loader)), 4), sufficiency=round(sum(suff) / max(1, len(suff)), 4))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--n', type=int, default=160)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='omni_trained.pt')
    args = ap.parse_args()
    res = train(epochs=args.epochs, batch_size=args.batch, lr=args.lr, n=args.n, seed=args.seed)
    ev = evaluate(res['model'], res['tokenizer'])
    print('eval', json.dumps(ev, ensure_ascii=False), flush=True)
    res['model'].save_checkpoint(args.out, tokenizer=res['tokenizer'], meta=dict(eval=ev))
    print('saved', os.path.abspath(args.out), flush=True)
if __name__ == '__main__':
    main()
