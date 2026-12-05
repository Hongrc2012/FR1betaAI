import math
import random
import torch
from fr1_omni_tokenizer import OmniTokenizer, IMG_ID, AUD_ID, BOS_ID
COLOR_WORDS = ('red', 'green', 'blue', 'yellow', 'purple')
SHAPE_WORDS = ('circle', 'square', 'triangle', 'rect')
TONE_WORDS = ('low', 'mid', 'high')

def build_corpus(n=400, seed=0):
    rng = random.Random(seed)
    texts = []
    for _ in range(n):
        c = rng.choice(COLOR_WORDS)
        s = rng.choice(SHAPE_WORDS)
        t = rng.choice(TONE_WORDS)
        texts.append(f'the {s} is {c}')
        texts.append(f'the tone is {t}')
        texts.append(f'a {c} {s} and a {t} tone')
        texts.append(f'what color is the {s} answer {c}')
        texts.append(f'describe the {s} it is {c}')
    texts.append('i do not know the answer unknown')
    texts.append('<result> the tool returned a value </result>')
    return texts

def make_tokenizer(vocab_size=512, seed=0):
    return OmniTokenizer.train(build_corpus(seed=seed), vocab_size=vocab_size, min_freq=1)

def render_image(color_idx, shape_idx, size=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.rand(3, size, size, generator=g) * 0.15
    pal = torch.tensor([[1.0, 0.1, 0.1], [0.1, 1.0, 0.2], [0.1, 0.3, 1.0], [1.0, 0.9, 0.1], [0.7, 0.2, 1.0]])
    col = pal[color_idx % len(pal)][:, None]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing='ij')
    kind = shape_idx % 4
    if kind == 0:
        m = xx ** 2 + yy ** 2 < 0.5
    elif kind == 1:
        m = (xx.abs() < 0.6) & (yy.abs() < 0.6)
    elif kind == 2:
        m = (yy > -0.6) & (yy < 0.6) & (yy < 2 * xx.abs() - 0.6)
    else:
        m = (xx.abs() < 0.8) & (yy.abs() < 0.4)
    img[:, m] = col + 0.02 * torch.randn(3, 1, generator=g)
    return img.clamp(0, 1)

def render_tone(tone_idx, length=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    freq = (110.0, 440.0, 1200.0)[tone_idx % 3]
    t = torch.arange(length).float() / 44100.0
    wave = 0.35 * torch.sin(2 * math.pi * freq * t)
    return (wave + 0.02 * torch.randn(length, generator=g)).float()

class OmniDataset:

    def __init__(self, tokenizer, n=160, seed=0, size=32, aud_len=4096):
        self.tok = tokenizer
        self.n = int(n)
        self.seed = int(seed)
        self.size = int(size)
        self.aud_len = int(aud_len)
        self.items = []
        rng = random.Random(seed)
        for i in range(n):
            c = rng.randrange(len(COLOR_WORDS))
            s = rng.randrange(len(SHAPE_WORDS))
            t = rng.randrange(len(TONE_WORDS))
            self.items.append(dict(ci=c, si=s, ti=t, idx=i))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        it = self.items[i]
        tok = self.tok
        if i % 3 == 0:
            prompt = [BOS_ID, IMG_ID]
            ans = tok.encode(f"the {SHAPE_WORDS[it['si']]} is {COLOR_WORDS[it['ci']]}", add_eos=True)
            ids = prompt + ans
            image = render_image(it['ci'], it['si'], self.size, self.seed * 10000 + i)
            audio = None
        elif i % 3 == 1:
            prompt = [BOS_ID, AUD_ID]
            ans = tok.encode(f"the tone is {TONE_WORDS[it['ti']]}", add_eos=True)
            ids = prompt + ans
            image = None
            audio = render_tone(it['ti'], self.aud_len, self.seed * 10000 + i)
        else:
            prompt = [BOS_ID, IMG_ID]
            ans = tok.encode(f"a {COLOR_WORDS[it['ci']]} {SHAPE_WORDS[it['si']]} and a {TONE_WORDS[it['ti']]} tone", add_eos=True)
            ids = prompt + ans
            image = render_image(it['ci'], it['si'], self.size, self.seed * 10000 + i)
            audio = None
        labels = list(ids)
        for j in range(len(prompt)):
            labels[j] = -100
        return dict(ids=ids, labels=labels, image=image, audio=audio)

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
    img_tpl = next((x['image'] for x in items if x['image'] is not None), None)
    if img_tpl is not None:
        image = torch.stack([x['image'] if x['image'] is not None else torch.zeros_like(img_tpl) for x in items])
    audio = None
    if any((x['audio'] is not None for x in items)):
        audio = torch.stack([x['audio'] if x['audio'] is not None else torch.zeros_like(next((y['audio'] for y in items if y['audio'] is not None))) for x in items])
    return dict(ids=ids, labels=labels, image=image, audio=audio)
