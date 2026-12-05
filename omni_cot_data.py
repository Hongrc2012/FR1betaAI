import random
import torch
import omni_data as D
from fr1_omni_tokenizer import BOS_ID, EOS_ID, IMG_ID, AUD_ID, THINK_ID
COT_PROMPTS = ('the shape is {s}; it looks {c}; so answer {c}', 'first find shape {s}; then color {c}; answer {c}', 'observe the {s}; its color is {c}; final answer {c}')
TONE_PROMPTS = ('listen to pitch; it is {t}; so answer {t}', 'the sound is {t}; therefore answer {t}')

def encode_cot(tokenizer, text):
    return tokenizer.encode(text, add_eos=False)

def build_chain_text(kind, shape='', color='', tone=''):
    rng = random.Random(hash((kind, shape, color, tone)) & 4294967295)
    if kind == 'tone':
        tpl = rng.choice(TONE_PROMPTS)
        return tpl.format(t=tone)
    tpl = rng.choice(COT_PROMPTS)
    return tpl.format(s=shape, c=color)

class CoTDataset:

    def __init__(self, tokenizer, n=160, seed=0, size=32, aud_len=4096, think_id=THINK_ID):
        self.tok = tokenizer
        self.n = int(n)
        self.seed = int(seed)
        self.size = int(size)
        self.aud_len = int(aud_len)
        self.think_id = int(think_id)
        self.items = []
        rng = random.Random(seed)
        for i in range(n):
            c = rng.randrange(len(D.COLOR_WORDS))
            s = rng.randrange(len(D.SHAPE_WORDS))
            t = rng.randrange(len(D.TONE_WORDS))
            self.items.append(dict(ci=c, si=s, ti=t, idx=i, kind=i % 3))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        it = self.items[i]
        tok = self.tok
        if it['kind'] == 1:
            prompt = [BOS_ID, AUD_ID]
            tone = D.TONE_WORDS[it['ti']]
            target = tone
            chain = build_chain_text('tone', tone=tone)
            ans_ids = encode_cot(tok, chain)
            ids = prompt + [self.think_id] + ans_ids + [EOS_ID]
            audio = D.render_tone(it['ti'], self.aud_len, self.seed * 10000 + i)
            image = None
        else:
            prompt = [BOS_ID, IMG_ID]
            shape = D.SHAPE_WORDS[it['si']]
            color = D.COLOR_WORDS[it['ci']]
            target = color
            chain = build_chain_text('image', shape=shape, color=color)
            ans_ids = encode_cot(tok, chain)
            ids = prompt + [self.think_id] + ans_ids + [EOS_ID]
            image = D.render_image(it['ci'], it['si'], self.size, self.seed * 10000 + i)
            audio = None
        labels = list(ids)
        for j in range(len(prompt)):
            labels[j] = -100
        return dict(ids=ids, labels=labels, image=image, audio=audio, target=target, meta=dict(kind=it['kind'], idx=i))

def collate(items, pad_id=0):
    max_t = max((len(x['ids']) for x in items))
    B = len(items)
    ids = torch.full((B, max_t), pad_id, dtype=torch.long)
    labels = torch.full((B, max_t), -100, dtype=torch.long)
    for b, x in enumerate(items):
        n = len(x['ids'])
        ids[b, :n] = torch.tensor(x['ids'], dtype=torch.long)
        labels[b, :n] = torch.tensor(x['labels'], dtype=torch.long)
    image = None
    tpl = next((x['image'] for x in items if x['image'] is not None), None)
    if tpl is not None:
        image = torch.stack([x['image'] if x['image'] is not None else torch.zeros_like(tpl) for x in items])
    audio = None
    atpl = next((x['audio'] for x in items if x['audio'] is not None), None)
    if atpl is not None:
        audio = torch.stack([x['audio'] if x['audio'] is not None else torch.zeros_like(atpl) for x in items])
    return dict(ids=ids, labels=labels, image=image, audio=audio)

def chain_reward(tokenizer, ids, color='', tone=''):
    text = tokenizer.decode(ids, skip_specials=True)
    target = color or tone
    if not target:
        return 0.0
    return 1.0 if target in text else 0.0
if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from omni_data import make_tokenizer
    tok = make_tokenizer(seed=0)
    ds = CoTDataset(tok, n=12, seed=0)
    s = ds[0]
    assert s['ids'][0] == BOS_ID
    assert s['ids'][2] == THINK_ID or s['ids'][2] == AUD_ID
    assert s['labels'][0] == -100 and s['labels'][1] == -100
    batch = collate([ds[i] for i in range(4)])
    assert batch['ids'].shape[0] == 4
    assert (batch['labels'] != -100).any()
    print('[OK] CoT 数据集', len(ds), '样本; ids', s['ids'].shape if hasattr(s['ids'], 'shape') else len(s['ids']))
    print('[OK] chain 样例:', tok.decode(s['ids'], skip_specials=True)[:90])
