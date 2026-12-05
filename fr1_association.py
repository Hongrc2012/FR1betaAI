import re
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
CONCEPTS = {'rectangle': {'zh': '长方形', 'aliases': ('矩形', '长方形'), 'cat': 'quad'}, 'square': {'zh': '正方形', 'aliases': ('正方形', '方块'), 'cat': 'quad'}, 'triangle': {'zh': '三角形', 'aliases': ('三角形',), 'cat': 'tri'}, 'parallelogram': {'zh': '平行四边形', 'aliases': ('平行四边形',), 'cat': 'quad'}, 'rhombus': {'zh': '菱形', 'aliases': ('菱形',), 'cat': 'quad'}, 'circle': {'zh': '圆', 'aliases': ('圆', '圆形'), 'cat': 'round'}, 'diagonal': {'zh': '对角线', 'aliases': ('对角线',), 'cat': 'feature'}, 'length': {'zh': '长', 'aliases': ('长', '长度'), 'cat': 'feature'}, 'width': {'zh': '宽', 'aliases': ('宽', '宽度'), 'cat': 'feature'}, 'side': {'zh': '边', 'aliases': ('边', '边长'), 'cat': 'feature'}, 'base': {'zh': '底', 'aliases': ('底', '底边'), 'cat': 'feature'}, 'height': {'zh': '高', 'aliases': ('高', '高度'), 'cat': 'feature'}, 'angle': {'zh': '角', 'aliases': ('角', '夹角'), 'cat': 'feature'}, 'right_angle': {'zh': '直角', 'aliases': ('直角',), 'cat': 'feature'}, 'hypotenuse': {'zh': '斜边', 'aliases': ('斜边',), 'cat': 'feature'}, 'perimeter': {'zh': '周长', 'aliases': ('周长',), 'cat': 'formula'}, 'area': {'zh': '面积', 'aliases': ('面积',), 'cat': 'formula'}, 'radius': {'zh': '半径', 'aliases': ('半径',), 'cat': 'feature'}, 'diameter': {'zh': '直径', 'aliases': ('直径',), 'cat': 'feature'}, 'symmetry': {'zh': '对称', 'aliases': ('对称', '对称性'), 'cat': 'property'}, 'parallel': {'zh': '平行', 'aliases': ('平行', '对边平行'), 'cat': 'property'}, 'equal': {'zh': '相等', 'aliases': ('相等', '等长'), 'cat': 'property'}, 'pig': {'zh': '猪', 'aliases': ('猪',), 'cat': 'animal'}, 'dog': {'zh': '狗', 'aliases': ('狗',), 'cat': 'animal'}, 'cat_animal': {'zh': '猫', 'aliases': ('猫',), 'cat': 'animal'}, 'apple': {'zh': '苹果', 'aliases': ('苹果',), 'cat': 'fruit'}, 'fruit': {'zh': '水果', 'aliases': ('水果',), 'cat': 'fruit'}, 'red': {'zh': '红', 'aliases': ('红', '红色'), 'cat': 'color'}, 'green': {'zh': '绿', 'aliases': ('绿', '绿色'), 'cat': 'color'}, 'blue': {'zh': '蓝', 'aliases': ('蓝', '蓝色'), 'cat': 'color'}, 'run': {'zh': '跑', 'aliases': ('跑', '奔跑'), 'cat': 'action'}, 'move': {'zh': '移动', 'aliases': ('移动',), 'cat': 'action'}, 'water': {'zh': '水', 'aliases': ('水',), 'cat': 'matter'}, 'fire': {'zh': '火', 'aliases': ('火',), 'cat': 'matter'}}
EDGES = [('rectangle', 'length', 1.0), ('rectangle', 'width', 1.0), ('rectangle', 'diagonal', 0.9), ('rectangle', 'perimeter', 0.9), ('rectangle', 'area', 0.9), ('rectangle', 'right_angle', 0.8), ('rectangle', 'square', 0.85), ('rectangle', 'parallelogram', 0.85), ('rectangle', 'triangle', 0.7), ('rectangle', 'parallel', 0.7), ('square', 'side', 1.0), ('square', 'perimeter', 0.9), ('square', 'area', 0.9), ('square', 'diagonal', 0.85), ('square', 'right_angle', 0.85), ('square', 'rectangle', 0.85), ('square', 'rhombus', 0.8), ('square', 'symmetry', 0.7), ('triangle', 'base', 1.0), ('triangle', 'height', 0.95), ('triangle', 'area', 0.9), ('triangle', 'perimeter', 0.8), ('triangle', 'hypotenuse', 0.8), ('triangle', 'angle', 0.8), ('triangle', 'rectangle', 0.7), ('triangle', 'right_angle', 0.7), ('parallelogram', 'base', 0.9), ('parallelogram', 'height', 0.9), ('parallelogram', 'area', 0.9), ('parallelogram', 'perimeter', 0.85), ('parallelogram', 'parallel', 0.95), ('parallelogram', 'angle', 0.8), ('parallelogram', 'rectangle', 0.85), ('parallelogram', 'rhombus', 0.7), ('parallelogram', 'diagonal', 0.7), ('rhombus', 'side', 0.95), ('rhombus', 'diagonal', 0.85), ('rhombus', 'area', 0.8), ('rhombus', 'square', 0.8), ('rhombus', 'parallelogram', 0.7), ('rhombus', 'symmetry', 0.8), ('diagonal', 'hypotenuse', 0.85), ('diagonal', 'triangle', 0.75), ('diagonal', 'rectangle', 0.75), ('diagonal', 'square', 0.7), ('length', 'width', 0.7), ('length', 'side', 0.6), ('width', 'height', 0.6), ('height', 'base', 0.7), ('perimeter', 'area', 0.6), ('area', 'height', 0.6), ('right_angle', 'angle', 0.8), ('angle', 'symmetry', 0.5), ('parallel', 'equal', 0.6), ('equal', 'symmetry', 0.6), ('circle', 'radius', 1.0), ('circle', 'diameter', 0.95), ('circle', 'area', 0.8), ('circle', 'perimeter', 0.8), ('circle', 'symmetry', 0.8), ('radius', 'diameter', 0.9), ('pig', 'dog', 0.5), ('pig', 'cat_animal', 0.5), ('pig', 'animal', 0.0), ('dog', 'cat_animal', 0.6), ('dog', 'run', 0.4), ('cat_animal', 'run', 0.3), ('apple', 'fruit', 0.95), ('apple', 'red', 0.6), ('apple', 'green', 0.5), ('fruit', 'red', 0.4), ('red', 'green', 0.3), ('green', 'blue', 0.3), ('run', 'move', 0.8), ('water', 'fire', 0.4)]
NAMES = sorted(CONCEPTS)
NAME2IDX = {n: i for i, n in enumerate(NAMES)}

def _norm(word):
    s = str(word).strip().lower()
    s = re.sub('\\s+', '', s)
    return s

def resolve(word):
    s = _norm(word)
    for n in NAMES:
        meta = CONCEPTS[n]
        if s == _norm(n) or s == _norm(meta['zh']):
            return n
        for a in meta['aliases']:
            if s == _norm(a):
                return n
    return None

def build_adjacency(edges=None, n=None):
    edges = EDGES if edges is None else edges
    n = len(NAMES) if n is None else n
    adj = torch.zeros(n, n, dtype=torch.float32)
    for a, b, w in edges:
        ia, ib = (NAME2IDX.get(a), NAME2IDX.get(b))
        if ia is None or ib is None:
            continue
        adj[ia, ib] = max(adj[ia, ib].item(), float(w))
        adj[ib, ia] = max(adj[ib, ia].item(), float(w))
    return adj

class ConceptGraph:

    def __init__(self, adjacency=None):
        self.adj = build_adjacency() if adjacency is None else adjacency
        self.names = list(NAMES)

    def associate(self, word, top_k=8, hops=2, decay=0.6, exclude_seed=True):
        seed = resolve(word) if isinstance(word, str) else word
        if seed is None or seed not in NAME2IDX:
            return []
        s = NAME2IDX[seed]
        act = torch.zeros(len(self.names), dtype=torch.float32)
        act[s] = 1.0
        seen = {s}
        for _ in range(max(0, int(hops))):
            nxt = act @ self.adj * float(decay)
            for i in seen:
                nxt[i] = 0.0
            act = act + nxt
            seen |= set(torch.where(nxt > 0.0001)[0].tolist())
        if exclude_seed:
            act[s] = 0.0
        scores, idx = torch.topk(act, min(int(top_k), len(self.names)))
        out = []
        for sc, i in zip(scores.tolist(), idx.tolist()):
            if sc <= 0.0001:
                continue
            out.append((self.names[i], round(sc, 4), CONCEPTS[self.names[i]]['zh']))
        return out

    def related(self, word, top_k=8):
        return self.associate(word, top_k=top_k, hops=1, decay=0.8)

    def category_of(self, word):
        name = resolve(word)
        return CONCEPTS[name]['cat'] if name else None

class LowRankAssociator(nn.Module):

    def __init__(self, n=None, d=32, k=8, seed=0):
        super().__init__()
        n = len(NAMES) if n is None else int(n)
        self.n, self.d, self.k = (n, int(d), int(k))
        torch.manual_seed(int(seed))
        self.emb = nn.Embedding(n, self.d)
        self.u = nn.Parameter(torch.randn(self.d, self.k) * 0.05)
        self.v = nn.Parameter(torch.randn(self.d, self.k) * 0.05)
        nn.init.normal_(self.emb.weight, std=0.05)

    def matrix(self):
        return self.u @ self.v.t()

    def score(self, i, j):
        ei = self.emb(i)
        ej = self.emb(j)
        m = self.matrix()
        return (ei @ m * ej).sum(-1)

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

def training_pairs(seed=0, n_neg=2):
    rng = random.Random(int(seed))
    pos = []
    for a, b, w in EDGES:
        ia, ib = (NAME2IDX.get(a), NAME2IDX.get(b))
        if ia is None or ib is None or float(w) <= 0.0:
            continue
        pos.append((ia, ib, 1.0))
    all_i = list(range(len(NAMES)))
    neg = []
    for ia, ib, _ in pos:
        for _ in range(int(n_neg)):
            jb = rng.choice(all_i)
            if jb != ia and jb != ib:
                neg.append((ia, jb, 0.0))
    return pos + neg

def train_associator(model=None, steps=600, lr=0.03, seed=0):
    m = model if model is not None else LowRankAssociator(seed=seed)
    opt = torch.optim.AdamW(m.parameters(), lr=float(lr), weight_decay=0.0001)
    pairs = training_pairs(seed=seed)
    ri = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    rj = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    ry = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
    hist = []
    for step in range(int(steps)):
        perm = torch.randperm(len(pairs))
        ii, jj, yy = (ri[perm], rj[perm], ry[perm])
        opt.zero_grad()
        logits = m.score(ii, jj)
        loss = F.binary_cross_entropy_with_logits(logits, yy)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == int(steps) - 1:
            hist.append((step, round(float(loss.detach()), 5)))
    return dict(model=m, history=hist)

class AssociativeMemory:

    def __init__(self, graph=None, learned=None):
        self.graph = graph if graph is not None else ConceptGraph()
        self.learned = learned

    def associate(self, word, top_k=8):
        symbolic = self.graph.associate(word, top_k=max(int(top_k) * 3, 12))
        if self.learned is None:
            return symbolic[:int(top_k)]
        name = resolve(word)
        if name is None or name not in NAME2IDX:
            return symbolic[:int(top_k)]
        i = torch.tensor([NAME2IDX[name]], dtype=torch.long)
        with torch.no_grad():
            logits = self.learned.score(i.repeat(len(NAMES)), torch.arange(len(NAMES))).squeeze(0)
        learned = {NAMES[j]: float(torch.sigmoid(logits[j])) for j in range(len(NAMES))}
        out = []
        for n, sc, zh in symbolic:
            comb = float(sc) * (0.6 + 0.8 * learned.get(n, 0.5))
            out.append((n, round(comb, 4), zh))
        out.sort(key=lambda x: -x[1])
        return out[:int(top_k)]

def report(mem, words=None):
    words = words or ['rectangle', 'diagonal', 'triangle', 'apple', 'car']
    return {w: mem.associate(w, top_k=5) for w in words}
if __name__ == '__main__':
    g = ConceptGraph()
    r = train_associator(steps=300)
    mem = AssociativeMemory(g, r['model'])
    print('concepts', len(NAMES), 'edges', len(EDGES), 'params', r['model'].param_count())
    print('loss', r['history'][0], '->', r['history'][-1])
    for w, items in report(mem).items():
        print(w, '->', [(x[1], x[2]) for x in items])
