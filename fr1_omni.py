import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_chaos import knowledge_boundary_signal, agent_trigger
from fr1_omni_tokenizer import OmniTokenizer, EOS_ID, PAD_ID, IMG_ID, AUD_ID, UNKNOWN_ID
BUILD = 'FR1beta107-omni'

def omni_config(vocab_size=1024, d=128, n_heads=4, n_layers=4, d_ff=512, max_seq=128, img_size=32, img_patch=8, img_channels=3, aud_len=4096, n_fft=512, hop_length=256, n_mels=32, aud_frame_patch=2, dropout=0.0, aux_w=0.05, seed=0):
    return dict(build=BUILD, vocab_size=int(vocab_size), d=int(d), n_heads=int(n_heads), n_layers=int(n_layers), d_ff=int(d_ff), max_seq=int(max_seq), img_size=int(img_size), img_patch=int(img_patch), img_channels=int(img_channels), aud_len=int(aud_len), n_fft=int(n_fft), hop_length=int(hop_length), n_mels=int(n_mels), aud_frame_patch=int(aud_frame_patch), dropout=float(dropout), aux_w=float(aux_w), seed=int(seed))
OMNI_BLUEPRINTS = {'P0_micro': dict(vocab_size=1024, d=96, n_heads=4, n_layers=3, d_ff=384, max_seq=96), 'P1_base': dict(vocab_size=2048, d=256, n_heads=8, n_layers=6, d_ff=1024, max_seq=256), 'P2_large': dict(vocab_size=8192, d=512, n_heads=16, n_layers=12, d_ff=2048, max_seq=512)}

def omni_blueprint(name='P0_micro', **overrides):
    cfg = omni_config(**OMNI_BLUEPRINTS.get(name, OMNI_BLUEPRINTS['P0_micro']))
    cfg.update(overrides)
    return cfg

class RotaryEmbedding(nn.Module):

    def __init__(self, dim, max_seq=512):
        super().__init__()
        inv = 1.0 / 10000 ** (torch.arange(0, dim, 2).float() / dim)
        self.register_buffer('inv_freq', inv)
        self.max_seq = int(max_seq)

    def forward(self, start, length, dtype, device):
        pos = torch.arange(start, start + length, device=device).float()
        ang = torch.outer(pos, self.inv_freq.to(device))
        return (ang.cos().to(dtype), ang.sin().to(dtype))

class CausalSelfAttention(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.d = cfg['d']
        self.h = cfg['n_heads']
        self.dh = self.d // self.h
        self.q = nn.Linear(self.d, self.d, bias=False)
        self.k = nn.Linear(self.d, self.d, bias=False)
        self.v = nn.Linear(self.d, self.d, bias=False)
        self.o = nn.Linear(self.d, self.d, bias=False)
        self.rope = RotaryEmbedding(self.dh, cfg['max_seq'])
        self.drop = nn.Dropout(cfg['dropout'])

    @staticmethod
    def _rotate(x, cos, sin):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)

    def forward(self, x, start=0, past=None, use_cache=False):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.dh).transpose(1, 2)
        cos, sin = self.rope(start, T, x.dtype, x.device)
        cos, sin = (cos[None, None], sin[None, None])
        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)
        if past is not None:
            pk, pv = past
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        scale = 1.0 / math.sqrt(self.dh)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale
        if past is None:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            att = att.masked_fill(mask[None, None], float('-inf'))
        att = F.softmax(att.float(), dim=-1).to(x.dtype)
        att = self.drop(att)
        y = torch.matmul(att, v).transpose(1, 2).reshape(B, T, self.d)
        y = self.o(y)
        return (y, (k, v) if use_cache else None)

class MLP(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg['d'], cfg['d_ff'])
        self.down = nn.Linear(cfg['d_ff'], cfg['d'])
        self.drop = nn.Dropout(cfg['dropout'])

    def forward(self, x):
        return self.drop(self.down(F.silu(self.up(x))))

class Block(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.n1 = nn.LayerNorm(cfg['d'])
        self.attn = CausalSelfAttention(cfg)
        self.n2 = nn.LayerNorm(cfg['d'])
        self.mlp = MLP(cfg)

    def forward(self, x, start=0, past=None, use_cache=False):
        a, kv = self.attn(self.n1(x), start, past, use_cache)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return (x, kv)

class VisionPatchEmbed(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        p = cfg['img_patch']
        c = cfg['img_channels']
        d = cfg['d']
        self.p = p
        self.grid = cfg['img_size'] // p
        self.n_patch = self.grid * self.grid
        self.proj = nn.Linear(p * p * c, d)
        self.pos = nn.Parameter(torch.randn(self.n_patch, d) * 0.02)

    def forward(self, image):
        B = image.shape[0]
        p = self.p
        unfold = F.unfold(image, kernel_size=p, stride=p)
        toks = unfold.transpose(1, 2)
        toks = self.proj(toks)
        return toks + self.pos[None]

class MelSpectrogram(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.n_fft = cfg['n_fft']
        self.hop = cfg['hop_length']
        self.n_mels = cfg['n_mels']
        self.frame_patch = cfg['aud_frame_patch']
        n_fft = self.n_fft
        mel_min = 0.0
        mel_max = 2595.0 * math.log10(1.0 + n_fft // 2 / 700.0)
        points = torch.linspace(mel_min, mel_max, self.n_mels + 2)
        hz = 700.0 * (10 ** (points / 2595.0) - 1.0)
        bins = torch.floor((n_fft + 1) * hz / 44100.0 * 2.0)
        bins = torch.clamp(bins, 0, n_fft // 2 + 1).long()
        fb = torch.zeros(self.n_mels, n_fft // 2 + 1)
        for i in range(self.n_mels):
            l, c, r = (bins[i].item(), bins[i + 1].item(), bins[i + 2].item())
            if c <= l:
                c = l + 1
            if r <= c:
                r = c + 1
            for j in range(l, c):
                fb[i, j] = (j - l) / max(1, c - l)
            for j in range(c, r):
                fb[i, j] = (r - j) / max(1, r - c)
        fb = fb / fb.sum(dim=1, keepdim=True).clamp_min(1e-06)
        self.register_buffer('window', torch.hann_window(n_fft))
        self.register_buffer('fb', fb)
        self.eps = 1e-06

    def forward(self, wave):
        wave = wave.float()
        if wave.shape[-1] < self.n_fft:
            wave = F.pad(wave, (0, self.n_fft - wave.shape[-1]))
        spec = torch.stft(wave, self.n_fft, hop_length=self.hop, window=self.window, return_complex=True)
        mag = spec.abs()
        mel = torch.matmul(self.fb.to(mag.device), mag)
        return torch.log(mel + self.eps)

class AudioPatchEmbed(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.feat = MelSpectrogram(cfg)
        fp = cfg['aud_frame_patch']
        d = cfg['d']
        self.fp = fp
        self.proj = nn.Linear(cfg['n_mels'] * fp, d)
        frames = cfg['aud_len'] // cfg['hop_length'] + 1
        self.n_patch = max(1, frames // fp)
        self.pos = nn.Parameter(torch.randn(self.n_patch, d) * 0.02)

    def forward(self, wave):
        mel = self.feat(wave)
        B, M, F = mel.shape
        keep = F // self.fp * self.fp
        mel = mel[..., :keep]
        mel = mel.view(B, M, keep // self.fp, self.fp)
        mel = mel.permute(0, 2, 1, 3).reshape(B, keep // self.fp, M * self.fp)
        toks = self.proj(mel)
        n = min(self.n_patch, toks.shape[1])
        return toks[:, :n] + self.pos[None, :n]

class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, fn):
        self.tools[str(name)] = fn
        return self

    def call(self, name, *args, **kwargs):
        fn = self.tools[str(name)]
        return fn(*args, **kwargs)

    def names(self):
        return tuple(sorted(self.tools))

class OmniLLM(nn.Module):
    MODES = ('text', 'image', 'audio')

    def __init__(self, cfg, tokenizer=None):
        super().__init__()
        self.cfg = cfg
        d = cfg['d']
        V = cfg['vocab_size']
        self.tok = nn.Embedding(V, d)
        self.img = VisionPatchEmbed(cfg)
        self.aud = AudioPatchEmbed(cfg)
        self.mod_emb = nn.Embedding(len(self.MODES), d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg['n_layers'])])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok.weight
        self.boundary_head = nn.Sequential(nn.Linear(d, max(8, d // 2)), nn.SiLU(), nn.Linear(max(8, d // 2), 1))
        self.tool_head = nn.Linear(d, 16)
        self.drop = nn.Dropout(cfg['dropout'])
        self.tokenizer = tokenizer
        self._tools = None
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @property
    def tools(self):
        if self._tools is None:
            self._tools = ToolRegistry()
        return self._tools

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def config(self):
        return dict(self.cfg)

    def _expand(self, ids, image=None, audio=None, labels=None):
        B, T = ids.shape
        embs, types, tgts = ([], [], [])
        for b in range(B):
            e, t, y = ([], [], [])
            for i in range(T):
                tid = int(ids[b, i].item())
                lab = int(labels[b, i].item()) if labels is not None else PAD_ID
                if tid == IMG_ID and image is not None:
                    e.append(self.tok(ids[b, i:i + 1]).squeeze(0))
                    t.append(0)
                    y.append(-100)
                    patch = self.img(image[b:b + 1]).squeeze(0)
                    for p in range(patch.shape[0]):
                        e.append(patch[p] + self.mod_emb(torch.tensor(1, device=ids.device)))
                        t.append(1)
                        y.append(-100)
                elif tid == AUD_ID and audio is not None:
                    e.append(self.tok(ids[b, i:i + 1]).squeeze(0))
                    t.append(0)
                    y.append(-100)
                    patch = self.aud(audio[b:b + 1]).squeeze(0)
                    for p in range(patch.shape[0]):
                        e.append(patch[p] + self.mod_emb(torch.tensor(2, device=ids.device)))
                        t.append(2)
                        y.append(-100)
                else:
                    e.append(self.tok(ids[b, i]))
                    t.append(0)
                    y.append(lab)
            embs.append(torch.stack(e, dim=0))
            types.append(torch.tensor(t, device=ids.device))
            tgts.append(torch.tensor(y, device=ids.device))
        L = max((len(e) for e in embs))
        d = self.cfg['d']
        out = torch.zeros(B, L, d, device=ids.device, dtype=embs[0].dtype)
        lab = torch.full((B, L), -100, device=ids.device, dtype=torch.long)
        mask = torch.zeros(B, L, device=ids.device, dtype=torch.bool)
        for b in range(B):
            n = embs[b].shape[0]
            out[b, :n] = embs[b]
            lab[b, :n] = tgts[b]
            mask[b, :n] = True
        return (out, lab, mask)

    def forward(self, ids, image=None, audio=None, labels=None, start=0, past=None, use_cache=False):
        if image is not None and image.dim() == 3:
            image = image.unsqueeze(0)
        if audio is not None and audio.dim() == 1:
            audio = audio.unsqueeze(0)
        x, lab, mask = self._expand(ids, image, audio, labels)
        x = self.drop(x)
        d = self.cfg['d']
        pos = torch.arange(start, start + x.shape[1], device=x.device)
        rope = self.blocks[0].attn.rope
        cos, sin = rope(start, x.shape[1], x.dtype, x.device)
        cos, sin = (cos[None, None], sin[None, None])
        h = x
        next_past = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            a, kv = blk.attn(blk.n1(h), start, past[i] if past else None, use_cache)
            h = h + a
            h = h + blk.mlp(blk.n2(h))
            if use_cache:
                next_past.append(kv)
        h = self.ln_f(h)
        logits = self.lm_head(h)
        suff = torch.sigmoid(self.boundary_head(h)).squeeze(-1)
        tool = self.tool_head(h)
        out = dict(logits=logits, hidden=h, labels=lab, mask=mask, sufficiency=suff, tool_logits=tool)
        if use_cache:
            out['past'] = next_past
        return out

    def loss(self, ids, image=None, audio=None, labels=None, label_smoothing=0.0):
        out = self.forward(ids, image, audio, labels)
        lg = out['logits'][:, :-1].reshape(-1, self.cfg['vocab_size']).float()
        tgt = out['labels'][:, 1:].reshape(-1)
        ce = F.cross_entropy(lg, tgt, ignore_index=-100, label_smoothing=label_smoothing)
        return ce

    @torch.no_grad()
    def generate(self, prompt_ids, image=None, audio=None, max_new_tokens=32, temperature=0.8, top_k=20, seed=0, start=0):
        self.eval()
        dev = self.tok.weight.device
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
        out = self.forward(ids, image, audio, start=start, use_cache=True)
        logits = out['logits'][:, -1:]
        past = out['past']
        length = out['logits'].shape[1]
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        result = []
        pos = start + length
        for _ in range(int(max_new_tokens)):
            lg = logits[0, -1].float() / max(1e-05, temperature)
            if top_k and top_k < lg.numel():
                vals, idx = torch.topk(lg, top_k)
                probs = torch.softmax(vals, dim=-1).cpu()
                pick = torch.multinomial(probs, 1, generator=gen).item()
                nxt = int(idx[pick].item())
            else:
                probs = torch.softmax(lg, dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            if nxt == EOS_ID or nxt == PAD_ID:
                break
            result.append(nxt)
            tok = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            step = self.forward(tok, start=pos, past=past, use_cache=True)
            logits = step['logits']
            past = step['past']
            pos += 1
        return result

    @torch.no_grad()
    def chat(self, messages, image=None, audio=None, **kw):
        tok = self.tokenizer if getattr(self, 'tokenizer', None) else None
        if tok is None:
            raise ValueError('tokenizer required')
        ids = tok.chat_template(messages)
        out = self.generate(ids, image, audio, **kw)
        return dict(ids=out, text=decode_answer(tok, out))

    def boundary(self, ids, image=None, audio=None):
        out = self.forward(ids, image, audio)
        mask = out['mask']
        h = out['hidden'][mask]
        suff = torch.sigmoid(self.boundary_head(h)).squeeze(-1)
        return (suff.mean(), out)

    def decide(self, ids, image=None, audio=None):
        self.eval()
        with torch.no_grad():
            suff, out = self.boundary(ids, image, audio)
            s = float(suff.item())
            kb = knowledge_boundary_signal(suff.unsqueeze(0))
            tool_logits = out['tool_logits'][out['mask']].mean(dim=0)
            fire, why, score = agent_trigger(suff.unsqueeze(0), torch.tensor(0.5), kb)
            return dict(sufficiency=round(s, 6), boundary=round(float(kb.item()), 6), refuse=bool(kb.item() > 0.5), answer_token=UNKNOWN_ID if kb.item() > 0.5 else None, tool=int(tool_logits.argmax().item()), tool_fire=bool(fire), reason=why, trigger_score=round(float(score), 6))

    def generate_with_tools(self, prompt_ids, image=None, audio=None, max_rounds=2, max_new_tokens=24, seed=0):
        self.eval()
        tok = self.tokenizer
        dev = self.tok.weight.device
        trace = []
        cur = list(prompt_ids)
        for rnd in range(int(max_rounds)):
            dec = self.decide(torch.tensor([cur], dtype=torch.long, device=dev), image, audio)
            if dec['refuse'] and self.tools.names():
                name = self.tools.names()[dec['tool'] % len(self.tools.names())]
                try:
                    value = self.tools.call(name)
                    rich = f' <result> {value} </result>'
                    cur = cur + tok.encode(rich)
                    trace.append(dict(round=rnd, refused=True, tool=name, result=str(value), decide=dec))
                    continue
                except Exception as exc:
                    trace.append(dict(round=rnd, refused=True, tool=name, result='', error=str(exc), decide=dec))
            out = self.generate(cur, image, audio, max_new_tokens=max_new_tokens, seed=seed + rnd)
            text = decode_answer(tok, out)
            trace.append(dict(round=rnd, refused=False, text=text, decide=dec))
            return dict(ids=out, text=text, trace=trace)
        out = self.generate(cur, image, audio, max_new_tokens=max_new_tokens, seed=seed)
        return dict(ids=out, text=decode_answer(tok, out), trace=trace)

    def save_checkpoint(self, path, tokenizer=None, meta=None):
        info = dict(cfg=self.config(), build=BUILD, param_count=self.param_count())
        if meta:
            info.update(meta)
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        payload = dict(info=info, state=self.state_dict())
        if tokenizer is not None or self.tokenizer is not None:
            payload['tokenizer'] = (tokenizer or self.tokenizer).to_dict()
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path, map_location='cpu'):
        payload = torch.load(path, map_location=map_location, weights_only=False)
        tok = None
        if 'tokenizer' in payload:
            tok = OmniTokenizer.load(payload['tokenizer'])
        model = cls(payload['info']['cfg'], tokenizer=tok)
        model.load_state_dict(payload['state'])
        return (model, payload['info'])

def decode_answer(tok, ids):
    parts = []
    for i in ids:
        t = tok.piece_of(i)
        if t.startswith('<') and t.endswith('>'):
            continue
        parts.append(t)
    return normalize_text(''.join(parts).replace('</w>', ' '))

def normalize_text(s):
    import re
    return re.sub('\\s+', ' ', s).strip()

def build(seed=0, device='cpu', tokenizer=None, **overrides):
    cfg = omni_config(seed=seed, **overrides)
    torch.manual_seed(int(seed))
    model = OmniLLM(cfg, tokenizer=tokenizer).to(device)
    return (model, cfg)
