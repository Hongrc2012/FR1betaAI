import argparse
import json
import os
import random
import torch
from fr1_omni import build, decode_answer
from omni_cot_data import CoTDataset, collate, chain_reward
from omni_data import make_tokenizer
from fr1_omni_tokenizer import THINK_ID, BOS_ID, EOS_ID

def accuracy(model, batch):
    out = model.forward(batch['ids'], batch['image'], batch['audio'], batch['labels'])
    lg = out['logits'][:, :-1].reshape(-1, model.cfg['vocab_size'])
    tgt = out['labels'][:, 1:].reshape(-1)
    m = tgt != -100
    if not m.any():
        return 0.0
    return float((lg.argmax(-1)[m] == tgt[m]).float().mean())

def train(tokenizer=None, epochs=40, batch_size=16, lr=0.003, n=160, seed=0, device='cpu', verbose=True, **model_kw):
    tok = tokenizer if tokenizer is not None else make_tokenizer(seed=seed)
    model = build(seed=seed, device=device, tokenizer=tok, vocab_size=tok.vocab_size, **model_kw)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    ds = CoTDataset(tok, n=n, seed=seed)
    rng = random.Random(seed + 1)
    history = []
    for ep in range(int(epochs)):
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        total, hit, nb = (0.0, 0.0, 0)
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
            hit += accuracy(model, batch)
            nb += 1
        rec = dict(epoch=ep, loss=round(total / max(1, nb), 5), acc=round(hit / max(1, nb), 5))
        history.append(rec)
        if verbose and (ep % 10 == 0 or ep == int(epochs) - 1):
            print('ep', ep, 'loss', rec['loss'], 'acc', rec['acc'], flush=True)
    return dict(model=model, tokenizer=tok, history=history, final=history[-1])

@torch.no_grad()
def evaluate_cot(model, tokenizer, n=60, seed=999, device='cpu'):
    ds = CoTDataset(tokenizer, n=n, seed=seed)
    tok_acc, think_hit, chain_hit = (0.0, 0.0, 0.0)
    samples = []
    for i in range(len(ds)):
        item = ds[i]
        prompt = item['ids'][:2]
        image = item['image']
        audio = item['audio']
        if image is not None and image.dim() == 3:
            image = image[None]
        if audio is not None and audio.dim() == 1:
            audio = audio[None]
        gen = model.generate(prompt, image, audio, max_new_tokens=48, seed=1000 + i)
        full = prompt + gen
        text = tokenizer.decode(full, skip_specials=True)
        tok_acc += chain_reward(tokenizer, gen, color=item.get('target', ''))
        if THINK_ID in gen[:1]:
            think_hit += 1.0
        if 'answer' in text:
            chain_hit += 1.0
        if len(samples) < 3:
            samples.append(text[:100])
    m = max(1, len(ds))
    return dict(answer_acc=round(tok_acc / m, 4), think_prefix=round(think_hit / m, 4), chain_marker=round(chain_hit / m, 4), samples=samples)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--n', type=int, default=160)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='omni_cot.pt')
    args = ap.parse_args()
    tok = make_tokenizer(seed=args.seed)
    res = train(tok, epochs=args.epochs, batch_size=args.batch, lr=args.lr, n=args.n, seed=args.seed)
    ev = evaluate_cot(res['model'], tok, seed=999)
    print('cot_eval', json.dumps(ev, ensure_ascii=False), flush=True)
    res['model'].save_checkpoint(args.out, tokenizer=tok, meta=dict(cot_eval=ev))
    print('saved', os.path.abspath(args.out), flush=True)
    with open('cot_results.json', 'w', encoding='utf-8') as f:
        json.dump(dict(history=res['history'], eval=ev), f, ensure_ascii=False, indent=1)
if __name__ == '__main__':
    main()
