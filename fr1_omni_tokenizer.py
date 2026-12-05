import json
import re
from collections import Counter
OMNI_SPECIALS = ['<pad>', '<unk>', '<bos>', '<eos>', '<sys>', '<user>', '<assistant>', '<think>', '<tool>', '<result>', '<img>', '</img>', '<aud>', '</aud>', '<unknown>']
PAD_ID, UNK_ID, BOS_ID, EOS_ID = (0, 1, 2, 3)
IMG_ID = OMNI_SPECIALS.index('<img>')
IMG_END_ID = OMNI_SPECIALS.index('</img>')
AUD_ID = OMNI_SPECIALS.index('<aud>')
AUD_END_ID = OMNI_SPECIALS.index('</aud>')
UNKNOWN_ID = OMNI_SPECIALS.index('<unknown>')
SYS_ID = OMNI_SPECIALS.index('<sys>')
USER_ID = OMNI_SPECIALS.index('<user>')
ASSIST_ID = OMNI_SPECIALS.index('<assistant>')
TOOL_ID = OMNI_SPECIALS.index('<tool>')
RESULT_ID = OMNI_SPECIALS.index('<result>')
THINK_ID = OMNI_SPECIALS.index('<think>')
N_OMNI_SPECIALS = len(OMNI_SPECIALS)
_SPECIAL_SET = frozenset(OMNI_SPECIALS)
WORD_END = '</w>'
_SEG_RE = re.compile("[\\u3400-\\u4dbf\\u4e00-\\u9fff]+|[A-Za-z]+(?:'[A-Za-z]+)?|\\d+(?:\\.\\d+)?|[+\\-*/=<>!?.,;:()\\[\\]{}]+|\\S", re.S)

def normalize(text):
    return re.sub('\\s+', ' ', text).strip()

def _segments(text):
    return [list(m.group(0)) + [WORD_END] for m in _SEG_RE.finditer(normalize(text))]

class OmniTokenizer:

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

    @classmethod
    def train(cls, texts, vocab_size=1024, min_freq=2):
        if isinstance(texts, str):
            texts = [texts]
        segs = []
        for t in texts:
            segs.extend(_segments(t))
        if not segs:
            raise ValueError('empty corpus')
        vocab = {s: i for i, s in enumerate(OMNI_SPECIALS)}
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
        return cls(vocab, merges, meta=dict(vocab_size_target=int(vocab_size), min_freq=int(min_freq), n_specials=N_OMNI_SPECIALS))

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

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [BOS_ID] if add_bos else []
        for seg in _segments(text):
            for piece in self._merge_seq(seg):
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

    def id_of(self, token):
        return self.vocab.get(token, UNK_ID)

    def chat_template(self, messages):
        ids = [BOS_ID]
        for role, content in messages:
            rid = {'system': SYS_ID, 'user': USER_ID, 'assistant': ASSIST_ID}.get(role, USER_ID)
            ids.append(rid)
            if isinstance(content, (list, tuple)):
                for piece in content:
                    if isinstance(piece, int):
                        ids.append(piece)
                    else:
                        ids.extend(self.encode(piece))
            else:
                ids.extend(self.encode(content))
        ids.append(ASSIST_ID)
        return ids

    def to_dict(self):
        return {'vocab': self.vocab, 'merges': [list(m) for m in self.merges], 'specials': list(OMNI_SPECIALS), 'meta': self.meta}

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1, sort_keys=True)

    @classmethod
    def load(cls, src):
        if isinstance(src, dict):
            d = src
        else:
            with open(src, 'r', encoding='utf-8') as f:
                d = json.load(f)
        return cls(d['vocab'], d['merges'], d.get('meta'))

    def fingerprint(self):
        blob = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        import hashlib
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()
