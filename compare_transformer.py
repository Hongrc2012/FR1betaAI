import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_scale import instantiate
from fr1_concepts import ConceptCorpus, ids_from_samples, exact_match, match_from_logits
from fr1_spec import SEED, NUM_LO, NUM_HI, MOD
from fr1_input_prior import prior_vector
BUILD = 'FR1beta107-compare'

class TinyTransformer(nn.Module):

    def __init__(self, vocab_size=120, d=192, n_layers=4, n_heads=4, d_ff=384, max_pos=64, pad_id=0, eos_id=3):
        super().__init__()
        self.d = int(d)
        self.h = int(n_heads)
        self.max_pos = int(max_pos)
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_pos, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d_ff, dropout=0.0, activation='gelu', batch_first=True, norm_first=True) for _ in range(int(n_layers))])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.pad_id, self.eos_id = (int(pad_id), int(eos_id))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def install_digit_prior(self, mode='log2bit'):
        k = self.tok.weight.shape[1]
        with torch.no_grad():
            for v in range(MOD):
                self.tok.weight[NUM_LO + v] = prior_vector(v, mode, k=k)
        return self

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def forward(self, ids):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0).expand(B, T)
        x = self.tok(ids) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=ids.device, dtype=torch.bool), 1)
        pad = ids == self.pad_id
        h = x
        for layer in self.layers:
            h = layer(h, src_mask=mask, src_key_padding_mask=pad)
        return dict(logits=self.head(self.ln(h)))

def _length_grouped_batches(pool, rng, steps, batch):
    groups = {}
    for s in pool:
        groups.setdefault(len(s['prefix']), []).append(s)
    for step in range(int(steps)):
        sub = []
        while len(sub) < int(batch):
            key = rng.choice(list(groups))
            sub.append(rng.choice(groups[key]))
        yield (step, sub[:int(batch)])

def train_transformer(model, corpus, steps=300, batch=32, lr=0.003, seed=0):
    torch.manual_seed(int(seed))
    rng = __import__('random').Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.0001)
    pool = corpus.single_train
    hist = []
    model.train()
    for step, sub in _length_grouped_batches(pool, rng, steps, batch):
        ids = ids_from_samples(sub)
        tgt = ids[:, -2]
        opt.zero_grad()
        lg = model.forward(ids)['logits'][:, -3, :]
        loss = F.cross_entropy(lg.float(), tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == int(steps) - 1:
            hist.append((step, round(float(loss.detach()), 6)))
    return dict(model=model, history=hist)

def train_fr1(model, corpus, steps=300, batch=32, lr=0.003, seed=0, io_only=True):
    torch.manual_seed(int(seed))
    rng = __import__('random').Random(seed)
    io_prefixes = ('tok_low.', 'tok_up.', 'pos.', 'out_down.', 'ln.', 'head_bias')
    params = []
    for n, p in model.named_parameters():
        trainable = not io_only or any((n.startswith(pre) for pre in io_prefixes))
        p.requires_grad_(bool(trainable))
        if trainable:
            params.append(p)
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0001)
    pool = corpus.single_train
    hist = []
    model.train()
    for step, sub in _length_grouped_batches(pool, rng, steps, batch):
        ids = ids_from_samples(sub)
        tgt = ids[:, -2]
        opt.zero_grad()
        logits = model.forward(ids, ordered=False)['logits']
        ce = F.cross_entropy(logits[:, -3, :].float(), tgt)
        loss = ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0 or step == int(steps) - 1:
            hist.append((step, round(float(loss.detach()), 6)))
    return dict(model=model, history=hist)

def evaluate_transformer(model, corpus, cap=512, batch=64):
    out = {}
    model.eval()
    with torch.no_grad():
        for name in ('single', 'compo', 'tri', 'ood'):
            samples = corpus.eval[name]
            if cap and len(samples) > cap:
                samples = samples[:int(cap)]
            corr = tot = 0
            groups = {}
            for s in samples:
                groups.setdefault(len(s['prefix']), []).append(s)
            for _, grp in groups.items():
                for i in range(0, len(grp), batch):
                    sub = grp[i:i + batch]
                    ids = ids_from_samples(sub)
                    lg = model.forward(ids)['logits'][:, -3, :]
                    ys = torch.tensor([s['y'] for s in sub])
                    a = match_from_logits(lg, ys)
                    corr += int(round(a * len(sub)))
                    tot += len(sub)
            out[name] = round(corr / max(tot, 1), 4)
    return out

def evaluate_fr1(model, corpus, cap=512, batch=64):
    out = {}
    for name in ('single', 'compo', 'tri', 'ood'):
        r = exact_match(model, corpus.eval[name], batch=batch, cap=cap)
        out[name] = round(r['acc'], 4)
    return out

def bench_forward(fn, repeat=20):
    t0 = time.time()
    for _ in range(int(repeat)):
        fn()
    return round((time.time() - t0) / max(1, repeat) * 1000, 3)

def run(steps=600, seed=SEED, cap=512):
    corpus = ConceptCorpus(seed=seed)
    fr1 = instantiate('mechanism', seed=seed)['model']
    from fr1_input_prior import install_input_prior
    install_input_prior(fr1, mode='log2bit')
    tf = TinyTransformer(vocab_size=120, d=192, n_layers=4, n_heads=4, d_ff=384, max_pos=64)
    tf.install_digit_prior(mode='log2bit')
    ids = ids_from_samples(corpus.single_train[:8])
    fr1_ms = bench_forward(lambda: fr1.forward(ids, ordered=False))
    tf_ms = bench_forward(lambda: tf.forward(ids))
    fr1_train = train_fr1(fr1, corpus, steps=steps, seed=seed)
    tf_train = train_transformer(tf, corpus, steps=steps, seed=seed)
    fr1_eval = evaluate_fr1(fr1, corpus, cap=cap)
    tf_eval = evaluate_transformer(tf, corpus, cap=cap)
    ids8 = ids_from_samples(corpus.single_train[:8])
    fr1_ms_trained = bench_forward(lambda: fr1.forward(ids8, ordered=False))
    tf_ms_trained = bench_forward(lambda: tf.forward(ids8))
    return dict(build=BUILD, task='concept algebra: [BOS] x ops [SEP] -> y (mod 64), single concepts train', seed=int(seed), steps=int(steps), cap=int(cap), fr1=dict(params=fr1.param_count(), architecture='non-Transformer gated chaotic core', loss_hist=fr1_train['history'], eval=fr1_eval, forward_ms=fr1_ms, forward_ms_trained=fr1_ms_trained), transformer=dict(params=tf.param_count(), architecture='Transformer encoder, matched params', loss_hist=tf_train['history'], eval=tf_eval, forward_ms=tf_ms, forward_ms_trained=tf_ms_trained), note='same data, same steps, same optimizer; single-concept training, held-out composition/triples and OOD are extrapolation tests; small synthetic task, not a general-capability benchmark')

def main():
    rep = run(steps=900)
    with open('compare_results.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print('params fr1', rep['fr1']['params'], 'tf', rep['transformer']['params'])
    print('fr1 loss', rep['fr1']['loss_hist'][0], '->', rep['fr1']['loss_hist'][-1])
    print('tf  loss', rep['transformer']['loss_hist'][0], '->', rep['transformer']['loss_hist'][-1])
    print('fr1 eval', rep['fr1']['eval'])
    print('tf  eval', rep['transformer']['eval'])
    print('fr1 ms', rep['fr1']['forward_ms_trained'], 'tf ms', rep['transformer']['forward_ms_trained'])
if __name__ == '__main__':
    main()
