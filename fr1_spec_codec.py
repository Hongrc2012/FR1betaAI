import hashlib
import json
import os
from fr1_spec import SEED, MOD, CURRICULUM as CURRICULUM2, PROBES as PROBES2
from fr1_hybrid_codec import HybridCodec, WIDTH, UNARY_DIM, BASE, PLACE_BITS
BUILD = 'FR1beta107'
CODENAME = ''
BASELINE = ''
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DIRECTION = ''
DEV2_BASELINE = ''
IMPROVEMENTS = {'hybrid_head': dict(id='①', name='HybridCodec  ood', target='ood x[48,63]', dev2_root_cause='FR1  NUM_LO:NUM_HI  64 **** softmax/CEythermometer', method='FR1 HybridCodec slice  64logits **** [0:32]  r=y%32 + [32:37] 5-bitq=y//32 +  27  active_mask()  masked BCE37  sigmoiddecode_valuey[0,63]  q{0,1}bit0  32', why_can_extrapolate='y  (q,r)  bit//', invariance='64attention/ KV cache', honesty='HybridCodec **** FR1  CEargmax ='), 'staged_curriculum': dict(id='②', name='tri', target='triheld-out', dev2_root_cause='FR1 Stage0 ****single_onlyop(0.1231)', method='3 L1  FR1 L2TRAINED_PAIRS  L3  TRAINED_TRIPLESFR1 **** HELD_OUT_PAIRS/TRIPLES', why_can_generalize='op', honesty='****FR1  triFR1 triA0(single_only)')}
ABLATIONS = {'A0_baseline': dict(head='ce', curriculum='single_only', role='FR1', improvements=[], main_decode='ce'), 'A1_hybrid': dict(head='hybrid', curriculum='single_only', role='', improvements=['hybrid_head'], main_decode='hybrid'), 'A2_staged': dict(head='ce', curriculum='staged', role='', improvements=['staged_curriculum'], main_decode='ce'), 'A3_joint': dict(head='hybrid', curriculum='staged', role='+', improvements=['hybrid_head', 'staged_curriculum'], main_decode='hybrid')}
ABLATION_ORDER = ('A0_baseline', 'A1_hybrid', 'A2_staged', 'A3_joint')
CURRICULUM = dict(seed=SEED, mechanism_steps0=CURRICULUM2['stage0_steps_mechanism'], mechanism_steps1=CURRICULUM2['stage1_steps_mechanism'], lr=CURRICULUM2['lr_mechanism'], batch=CURRICULUM2['batch'], staged_levels=(dict(name='L1_single', frac=(0.0, 1 / 3), pool_weights=dict(single=1.0, pair=0.0, triple=0.0), unlock_concepts=True, note='FR1  40%  6'), dict(name='L2_pair', frac=(1 / 3, 2 / 3), pool_weights=dict(single=0.6, pair=0.4, triple=0.0), unlock_concepts=False, note='TRAINED_PAIRSheld-out'), dict(name='L3_triple', frac=(2 / 3, 1.0), pool_weights=dict(single=0.5, pair=0.3, triple=0.2), unlock_concepts=False, note='TRAINED_TRIPLESheld-out')), hybrid=dict(codec='hybrid_unary_plus_placevalue', width=WIDTH, unary_dim=UNARY_DIM, base=BASE, place_bits=PLACE_BITS, value_range=f'0..{MOD - 1}q{{0,1}} bit0 ', mask='HybridCodec.active_mask()37 27', loss='masked BCEWithLogits on  slice (SEP )', decode='sigmoid  HybridCodec.decode_value'), eval_include=('single', 'compo', 'tri', 'ood', 'ood_compo', 'novel'), eval_batch=64, cap=None, train_scope=CURRICULUM2['train_scope'], optimizer='adam', stage1_strategies=('naive',), omp_threads=CURRICULUM2['omp_threads'], train_ordered=CURRICULUM2['train_ordered'], digit_scale=CURRICULUM2['digit_scale'])
GATE = ''
HONEST_BOUNDARIES = []
ACHIEVED_CANDIDATE = ['HybridCodec //', 'L1 L2 L3', '', '+']
DESIGN_INVARIANTS = {}

def gate_fingerprint():
    blob = json.dumps(dict(gate=GATE, ablations=ABLATIONS, ablation_order=list(ABLATION_ORDER), curriculum=CURRICULUM), sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()

def hybrid_codec():
    return HybridCodec()

def spec_report():
    return dict(build=BUILD, codename=CODENAME, baseline=BASELINE, user_direction=USER_DIRECTION, dev2_baseline=DEV2_BASELINE, improvements=IMPROVEMENTS, ablations=ABLATIONS, ablation_order=list(ABLATION_ORDER), curriculum=CURRICULUM, gate=GATE, gate_fingerprint=gate_fingerprint(), probes=[dict(row=p['row'], name=p['name']) for p in PROBES2], achieved_candidate=ACHIEVED_CANDIDATE, honest_boundaries=HONEST_BOUNDARIES, design_invariants=DESIGN_INVARIANTS, hybrid_codec_config=HybridCodec().config())
