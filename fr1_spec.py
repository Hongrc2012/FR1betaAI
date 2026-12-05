import itertools
import os
BUILD = 'FR1beta107'
CODENAME = ''
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 0
BASELINE = ''
CLAIM_UNDER_TEST = ''
PROBES = [dict(row=1, name='', spec='5-8  next-token', source='', metric='single_acc', baseline='1/64'), dict(row=2, name='/', spec='held-out /', source='5-8   /', metric='compo_acc / tri_acc / ood_acc', baseline='1/64 +'), dict(row=3, name='', spec='state_dictloss  FR1', source='', metric='max|Δ| / n_params_updated', baseline='FR1'), dict(row=4, name='B/', spec='A BB (plasticity)  A (retention)5', source='4', metric='plasticity / retention / forgetting', baseline='naive  SGD')]
MOD = 64
NUM_LO, NUM_HI = (10, 74)
SEP_ID = 4
PAD_ID, UNK_ID, BOS_ID, EOS_ID = (0, 1, 2, 3)
VOCAB_SIZE = 120
CONCEPT_ID0 = 100
TRAIN_X = tuple(range(0, 48))
OOD_X = tuple(range(48, 64))

def _inc1(x):
    return (x + 1) % MOD

def _dec1(x):
    return (x - 1) % MOD

def _double(x):
    return 2 * x % MOD

def _halve(x):
    return x // 2

def _inc3(x):
    return (x + 3) % MOD

def _triple(x):
    return 3 * x % MOD

def _neg(x):
    return -x % MOD

def _rot1(x):
    return x << 1 & MOD - 1 | x >> 5 & 1
CONCEPTS = {'INC1': dict(fn=_inc1, base=True, tau=-0.3, desc=''), 'DEC1': dict(fn=_dec1, base=True, tau=-0.3, desc=''), 'DOUBLE': dict(fn=_double, base=True, tau=-0.3, desc=''), 'HALVE': dict(fn=_halve, base=True, tau=-0.3, desc='()'), 'INC3': dict(fn=_inc3, base=True, tau=-0.3, desc=''), 'TRIPLE': dict(fn=_triple, base=True, tau=-0.3, desc=''), 'NEG': dict(fn=_neg, base=False, tau=+0.2, desc='B'), 'ROT1': dict(fn=_rot1, base=False, tau=+0.2, desc='B2')}
CONCEPT_ORDER = tuple(CONCEPTS.keys())
CONCEPT_ID = {n: CONCEPT_ID0 + i for i, n in enumerate(CONCEPT_ORDER)}
BASE_CONCEPTS = tuple((n for n in CONCEPT_ORDER if CONCEPTS[n]['base']))
NOVEL_CONCEPTS = tuple((n for n in CONCEPT_ORDER if not CONCEPTS[n]['base']))
PHASE_TAU = {n: CONCEPTS[n]['tau'] for n in CONCEPT_ORDER}
TAU_OLD, TAU_NEW = (-0.3, +0.2)

def apply_concepts(x, ops):
    for op in ops:
        x = CONCEPTS[op]['fn'](x) % MOD
    return x % MOD
_ALL_PAIRS = tuple(itertools.product(BASE_CONCEPTS, repeat=2))
_HELD_OUT_IDX = tuple(sorted({(i * 7 + 3) % len(_ALL_PAIRS) for i in range(16)}))
HELD_OUT_PAIRS = tuple((_ALL_PAIRS[i] for i in _HELD_OUT_IDX))
TRAINED_PAIRS = tuple((p for p in _ALL_PAIRS if p not in HELD_OUT_PAIRS))
_ALL_TRIPLES = tuple(itertools.product(BASE_CONCEPTS, repeat=3))
_TRAIN_TRIPLE_IDX = tuple(sorted({(i * 11 + 5) % len(_ALL_TRIPLES) for i in range(48)}))
TRAINED_TRIPLES = tuple((_ALL_TRIPLES[i] for i in _TRAIN_TRIPLE_IDX))
_HELD_OUT_TRI_IDX = tuple(sorted({(i * 13 + 97) % len(_ALL_TRIPLES) for i in range(28) if (i * 13 + 97) % len(_ALL_TRIPLES) not in _TRAIN_TRIPLE_IDX}))
HELD_OUT_TRIPLES = tuple((_ALL_TRIPLES[i] for i in _HELD_OUT_TRI_IDX))
assert not set(TRAINED_TRIPLES) & set(HELD_OUT_TRIPLES), ''
STRATEGIES = {'naive': 'SGD', 'replay': '', 'ewc': 'Stage0  Fisher  +  *Stage1  /2F(*)', 'freeze_isolation': 'head_bias / tok_low', 'phase_gated': '=-0.3  =+0.2FiLM  +'}
CURRICULUM = dict(seed=SEED, lr_mechanism=0.003, lr_0p5B=0.003, batch=32, stage0_steps_mechanism=300, stage1_steps_mechanism=90, stage0_steps_0p5B=120, stage1_steps_0p5B=24, stage0_steps_0p5B_full=300, stage1_steps_0p5B_full=24, replay_per_concept=8, replay_frac=0.25, ewc_lambda=40.0, ewc_fisher_samples=256, probe_every=10, digit_scale=0.1, train_ordered=False, infer_at_edge=True, phase_policy='ordered=Falsex/op150    FR1FR1  train ordered', train_scope='io_only', train_scope_note='(//)belief loss  4.1acc300  acc=1.0****FR1', digit_encoding='thermometer', digit_encoding_note='V8.1 UnaryCodec / FR1 HybridCodectoken  thermometer//OOD400acc 0.2880.528', stage0_pool='single_only', stage0_pool_note='Stage0 ** 6 **/  held-outTRAINED_PAIRS/TRAINED_TRIPLES', omp_threads=4)
RANDOM_BASELINE = 1.0 / MOD
ACHIEVED = ['state_dict', '', '5-8   held-out /', 'B / + 5']
HONEST_BOUNDARIES = []
DESIGN_INVARIANTS = {}

def probe_table():
    return [dict(row=p['row'], name=p['name'], spec=p['spec'], source=p['source'], metric=p['metric'], baseline=p['baseline']) for p in PROBES]

def spec_report():
    return dict(build=BUILD, codename=CODENAME, baseline=BASELINE, claim=CLAIM_UNDER_TEST, probes=probe_table(), concept_algebra=dict(mod=MOD, vocab_size=VOCAB_SIZE, semantics='y = opN(...op1(x)) mod 64 [BOS] x ops [SEP] y [EOS]', n_base=len(BASE_CONCEPTS), n_novel=len(NOVEL_CONCEPTS), base=list(BASE_CONCEPTS), novel=list(NOVEL_CONCEPTS), train_x=[TRAIN_X[0], TRAIN_X[-1]], ood_x=[OOD_X[0], OOD_X[-1]], n_pairs_all=len(_ALL_PAIRS), n_pairs_train=len(TRAINED_PAIRS), n_pairs_heldout=len(HELD_OUT_PAIRS), n_triples_all=len(_ALL_TRIPLES), n_triples_train=len(TRAINED_TRIPLES), n_triples_heldout=len(HELD_OUT_TRIPLES), random_baseline=RANDOM_BASELINE), strategies=STRATEGIES, curriculum=CURRICULUM, achieved=ACHIEVED, honest_boundaries=HONEST_BOUNDARIES, design_invariants=DESIGN_INVARIANTS)
