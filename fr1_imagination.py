import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sympy as sp

class ShapeConcept:

    def __init__(self, name, params, props, formulas, source=None, op=None):
        self.name = str(name)
        self.params = tuple(params)
        self.props = tuple(props)
        self.formulas = dict(formulas)
        self.source = source
        self.op = op

    def to_dict(self):
        return dict(name=self.name, params=list(self.params), props=list(self.props), formulas={k: sp.sstr(v) for k, v in self.formulas.items()}, source=self.source, op=self.op)

    def describe(self, lang='zh'):
        f = self.formulas
        fmt = lambda e: sp.sstr(sp.simplify(e))
        if lang == 'zh':
            lines = ['定义:' + self.name]
            lines.append('性质:' + ';'.join(self.props))
            for key, label in (('perimeter', '周长'), ('area', '面积'), ('diagonal', '对角线'), ('diagonal2', '另一对角线')):
                if key in f:
                    lines.append(label + '=' + fmt(f[key]))
            return ' '.join(lines)
        lines = ['definition:' + self.name, 'props:' + ','.join(self.props)]
        for key in ('perimeter', 'area', 'diagonal', 'diagonal2'):
            if key in f:
                lines.append(key + '=' + fmt(f[key]))
        return ' '.join(lines)

def rectangle_concept():
    a, b = sp.symbols('a b', positive=True)
    return ShapeConcept(name='rectangle', params=(a, b), props=('four_sides', 'four_right_angles', 'opposite_sides_equal', 'opposite_sides_parallel', 'diagonals_equal_bisect'), formulas=dict(perimeter=2 * (a + b), area=a * b, diagonal=sp.sqrt(a ** 2 + b ** 2)))

def _op_equal_sides(src):
    a, b = src.params
    s = sp.symbols('s', positive=True)
    sub = {a: s, b: s}
    f = {k: sp.simplify(v.subs(sub)) for k, v in src.formulas.items()}
    f['diagonal'] = sp.sqrt(2) * s
    return ShapeConcept(name='square', params=(s,), props=('four_sides', 'four_equal_sides', 'four_right_angles', 'diagonals_equal_perpendicular_bisect', 'symmetry_4'), formulas=f, source=src.name, op='equal_sides')

def _op_shear(src):
    a, b = src.params
    c, th = sp.symbols('c theta', positive=True)
    h = c * sp.sin(th)
    area = sp.simplify(src.formulas['area'].subs(b, h))
    perim = sp.simplify(src.formulas['perimeter'].subs(b, c))
    d1 = sp.sqrt(a ** 2 + c ** 2 + 2 * a * c * sp.cos(th))
    d2 = sp.sqrt(a ** 2 + c ** 2 - 2 * a * c * sp.cos(th))
    return ShapeConcept(name='parallelogram', params=(a, c, th), props=('four_sides', 'opposite_sides_equal', 'opposite_sides_parallel', 'diagonals_bisect', 'height=c*sin(theta)'), formulas=dict(perimeter=perim, area=area, diagonal=d1, diagonal2=d2), source=src.name, op='shear')

def _op_diagonal_halve(src):
    a, b = src.params
    diag = src.formulas['diagonal']
    area = sp.simplify(src.formulas['area'] / 2)
    perim = sp.simplify(a + b + diag)
    return ShapeConcept(name='triangle', params=(a, b), props=('three_sides', 'angle_sum_pi', 'one_right_angle', 'hypotenuse=diagonal'), formulas=dict(perimeter=perim, area=area, hypotenuse=diag), source=src.name, op='diagonal_halve')
OPERATORS = {'equal_sides': _op_equal_sides, 'shear': _op_shear, 'diagonal_halve': _op_diagonal_halve}

class OperatorGate(nn.Module):

    def __init__(self, d=16, k=4, seed=0):
        super().__init__()
        torch.manual_seed(int(seed))
        self.d, self.k = (int(d), int(k))
        self.emb = nn.Parameter(torch.randn(len(OPERATORS), self.d) * 0.1)
        self.u = nn.Parameter(torch.randn(self.d, self.k) * 0.1)
        self.v = nn.Parameter(torch.randn(self.d, self.k) * 0.1)
        self.ctx = nn.Parameter(torch.randn(self.d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(len(OPERATORS)))

    def logits(self, ctx=None):
        c = self.ctx if ctx is None else ctx
        m = self.u @ self.v.t()
        return (self.emb @ m * c).sum(-1) + self.bias

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))
_OP_NAMES = tuple(OPERATORS)

def context_for(concept):
    props = ' '.join(concept.props)
    feats = [1.0 if 'four_right_angles' in props else 0.0, 1.0 if 'four_equal_sides' in props else 0.0, 1.0 if 'opposite_sides_parallel' in props else 0.0, 1.0 if 'diagonals' in props else 0.0, 1.0 if 'opposite_sides_equal' in props else 0.0, float(len(concept.params)) / 4.0, float(len(concept.props)) / 8.0, 1.0 if 'diagonals_equal_bisect' in props else 0.0]
    while len(feats) < 16:
        feats.append(0.0)
    return torch.tensor(feats[:16], dtype=torch.float32)

def train_gate(steps=500, lr=0.03, seed=0):
    gate = OperatorGate(seed=seed)
    opt = torch.optim.AdamW(gate.parameters(), lr=float(lr), weight_decay=0.0001)
    pref = torch.tensor([0.9, 0.72, 0.82])
    ctx = context_for(rectangle_concept())
    hist = []
    for step in range(int(steps)):
        opt.zero_grad()
        lg = gate.logits(ctx)
        loss = F.mse_loss(torch.sigmoid(lg), pref)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == int(steps) - 1:
            hist.append((step, round(float(loss.detach()), 6)))
    return dict(gate=gate, history=hist)

def verify(concept, tol=1e-09):
    checks = []
    f = concept.formulas
    if concept.name == 'square':
        s = concept.params[0]
        checks.append(('diagonal_sq_eq_2_area', abs(float((f['diagonal'] ** 2 - 2 * f['area']).subs(s, 3.0))) < tol))
        checks.append(('perimeter_eq_4s', abs(float((f['perimeter'] - 4 * s).subs(s, 2.5))) < tol))
    elif concept.name == 'parallelogram':
        a, c, th = concept.params
        subs = {a: 3.0, c: 2.0, th: sp.pi / 3}
        area = float(f['area'].subs(subs))
        checks.append(('area_eq_base_times_height', abs(area - 3.0 * 2.0 * math.sin(math.pi / 3)) < tol))
        d1 = float(f['diagonal'].subs(subs))
        d2 = float(f['diagonal2'].subs(subs))
        checks.append(('parallelogram_law', abs(d1 ** 2 + d2 ** 2 - 2 * (3.0 ** 2 + 2.0 ** 2)) < 1e-06))
    elif concept.name == 'triangle':
        a, b = concept.params
        diag = f['hypotenuse']
        checks.append(('pythagoras', abs(float((diag ** 2 - a ** 2 - b ** 2).subs({a: 3.0, b: 4.0}))) < tol))
        checks.append(('area_half_of_rectangle', abs(float((f['area'] - a * b / 2).subs({a: 3.0, b: 4.0}))) < tol))
    else:
        checks.append(('trivial', True))
    return dict(name=concept.name, checks=checks, passed=all((ok for _, ok in checks)))

class ImaginationEngine:

    def __init__(self, gate=None):
        self.gate = gate
        self.seed = rectangle_concept()

    def imagine(self, seed=None, operators=None, boldness=0.5):
        seed = seed if seed is not None else self.seed
        ops = list(operators) if operators else list(OPERATORS)
        results = []
        for name in ops:
            fn = OPERATORS.get(name)
            if fn is None:
                continue
            concept = fn(seed)
            check = verify(concept)
            weight = 1.0
            if self.gate is not None:
                idx = _OP_NAMES.index(name)
                lg = self.gate.logits(context_for(seed))
                weight = float(torch.sigmoid(lg[idx]).detach())
            novelty = round(0.3 + 0.7 * boldness, 4)
            results.append(dict(operator=name, concept=concept.to_dict(), description=concept.describe('zh'), derivation=seed.name + ' -> ' + concept.name + ' via ' + name, verification=check, confidence=round(weight, 4), novelty=novelty))
        return results

    def imagine_from_definition(self, definition_text, operators=None, boldness=0.6):
        parsed = self._parse_definition(definition_text)
        if parsed is None:
            parsed = self.seed
        return self.imagine(parsed, operators, boldness)

    def _parse_definition(self, text):
        if not isinstance(text, str):
            return None
        low = text.lower()
        if 'rect' in low or '长方形' in text or '矩形' in text:
            return self.seed
        if 'square' in low or '正方形' in text:
            return _op_equal_sides(self.seed)
        return None

    def chain_report(self, boldness=0.6):
        gate = train_gate()['gate'] if self.gate is None else self.gate
        eng = ImaginationEngine(gate)
        derived = eng.imagine(self.seed, boldness=boldness)
        return dict(seed=self.seed.to_dict(), seed_description=self.seed.describe('zh'), derived=derived, all_verified=all((d['verification']['passed'] for d in derived)), n_derived=len(derived), honest='symbolic structure-mapping extrapolation; formulas verified by sympy; not free-form language generation or general intelligence')

def demo():
    eng = ImaginationEngine()
    rep = eng.chain_report()
    print('seed:', rep['seed_description'])
    for d in rep['derived']:
        print(d['operator'], '->', d['concept']['name'], 'verified=', d['verification']['passed'], 'conf=', d['confidence'])
        print('   ', d['description'])
    print('all_verified', rep['all_verified'])
    return rep
if __name__ == '__main__':
    demo()
