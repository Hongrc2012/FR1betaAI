import hashlib
import json
import re
from collections import Counter
from fr1_bpe import WORD_END, normalize
SPECIALS_BETA1 = ['<pad>', '<unk>', '<bos>', '<eos>', '<zh>', '<en>', '<code>', '<math>', '<tool>', '<result>', '<sys>', '<user>', '<assistant>', '<think>']
PAD_ID, UNK_ID, BOS_ID, EOS_ID = (0, 1, 2, 3)
N_SPECIALS = len(SPECIALS_BETA1)
_SPECIAL_SET = frozenset(SPECIALS_BETA1)
_PRESEG_RE = re.compile("<code>.*?</code>|`[^`]+`|[\\u3400-\\u4dbf\\u4e00-\\u9fff]+|[A-Za-z]+(?:'[A-Za-z]+)?|\\d+(?:\\.\\d+)?|[+\\-*/=<>^%&|!]+|\\S", re.S)
_LANG_PRIORITY = ('code', 'math', 'zh', 'en')
_TAG_OF = {'code': '<code>', 'math': '<math>', 'zh': '<zh>', 'en': '<en>'}

def presegment(text):
    out, pos = ([], 0)
    for m in _PRESEG_RE.finditer(text):
        if m.start() > pos:
            gap = text[pos:m.start()]
            if gap.strip():
                out.append(('punct', gap))
        s = m.group(0)
        if s.startswith('<code>') or s.startswith('`'):
            lang = 'code'
        elif re.match('[\\u3400-\\u4dbf\\u4e00-\\u9fff]', s[0]):
            lang = 'zh'
        elif s[0].isalpha():
            lang = 'en'
        elif s[0].isdigit():
            lang = 'num'
        elif re.fullmatch('[+\\-*/=<>^%&|!]+', s):
            lang = 'math'
        else:
            lang = 'punct'
        out.append((lang, s))
        pos = m.end()
    if pos < len(text):
        out.append(('punct', text[pos:]))
    return out

def dominant_tag(seg):
    langs = {'math' if l == 'num' else l for l, _ in presegment(seg)}
    for l in _LANG_PRIORITY:
        if l in langs:
            return _TAG_OF[l]
    return None

def _segments(text):
    return [list(seg) + [WORD_END] for seg in re.findall('\\S+', text)]

class Beta1Tokenizer:

    def __init__(self, vocab=None, merges=None, meta=None):
        self.vocab = dict(vocab) if vocab else {}
        self.merges = [tuple(m) for m in merges or []]
        self.meta = dict(meta or {})
        self._rank = {m: i for i, m in enumerate(self.merges)}
        self._id2tok = {i: t for t, i in self.vocab.items()}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def n_merges(self):
        return len(self.merges)

    @property
    def n_specials(self):
        return N_SPECIALS

    @classmethod
    def train(cls, texts, vocab_size=2048, min_freq=2):
        if isinstance(texts, str):
            texts = [texts]
        segs = []
        for t in texts:
            segs.extend(_segments(t))
        if not segs:
            raise ValueError('')
        vocab = {s: i for i, s in enumerate(SPECIALS_BETA1)}
        for ch in sorted({c for s in segs for c in s}):
            vocab.setdefault(ch, len(vocab))
        work = [list(s) for s in segs]
        merges = []
        while len(vocab) < int(vocab_size):
            cnt = Counter()
            for s in work:
                for a, b in zip(s, s[1:]):
                    cnt[a, b] += 1
            if not cnt:
                break
            top = max(cnt.values())
            if top < int(min_freq):
                break
            a, b = sorted((p for p, f in cnt.items() if f == top))[0]
            merged = a + b
            merges.append((a, b))
            if merged not in vocab:
                vocab[merged] = len(vocab)
            nxt = []
            for s in work:
                out, i = ([], 0)
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and (s[i + 1] == b):
                        out.append(merged)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                nxt.append(out)
            work = nxt
        return cls(vocab, merges, meta=dict(vocab_size_target=int(vocab_size), min_freq=int(min_freq), n_specials=N_SPECIALS))

    def _merge_seq(self, seq):
        s = list(seq)
        while True:
            best_i, best_r = (None, None)
            for i in range(len(s) - 1):
                r = self._rank.get((s[i], s[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = (i, r)
            if best_i is None:
                return s
            s[best_i:best_i + 2] = [s[best_i] + s[best_i + 1]]

    def encode(self, text, add_bos=False, add_eos=False, add_lang_tags=True):
        ids = [BOS_ID] if add_bos else []
        for seg in re.findall('\\S+', text):
            if add_lang_tags:
                tag = dominant_tag(seg)
                if tag is not None:
                    ids.append(self.vocab.get(tag, UNK_ID))
            for piece in self._merge_seq(list(seg) + [WORD_END]):
                ids.append(self.vocab.get(piece, UNK_ID))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids, skip_specials=True):
        parts = []
        for i in ids:
            tok = self._id2tok.get(int(i), '<unk>')
            if skip_specials and tok in _SPECIAL_SET:
                continue
            parts.append(tok)
        return normalize(''.join(parts).replace(WORD_END, ' '))

    def piece_of(self, i):
        return self._id2tok.get(int(i), '<unk>')

    def inspect(self, text):
        return [dict(lang=l, surface=s, tag=dominant_tag(s)) for l, s in presegment(text)]

    def coverage(self, texts, add_lang_tags=False):
        if isinstance(texts, str):
            texts = [texts]
        total = unk = 0
        for t in texts:
            for i in self.encode(t, add_lang_tags=add_lang_tags):
                total += 1
                if i == UNK_ID:
                    unk += 1
        return dict(tokens=total, unk=unk, coverage=1.0 - unk / max(total, 1))

    def to_dict(self):
        return {'vocab': self.vocab, 'merges': [list(m) for m in self.merges], 'specials': list(SPECIALS_BETA1), 'meta': self.meta}

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1, sort_keys=True)

    @classmethod
    def load(cls, src):
        d = src if isinstance(src, dict) else json.load(open(src, 'r', encoding='utf-8'))
        return cls(d['vocab'], d['merges'], d.get('meta', {}))

    def fingerprint(self):
        blob = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()
