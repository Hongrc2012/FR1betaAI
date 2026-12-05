import hashlib
import json
import os
from fr1_spec import SEED, RANDOM_BASELINE, CURRICULUM as CURRICULUM2
from fr1_spec_codec import DEV2_BASELINE
BUILD = 'FR1beta107'
CODENAME = ''
BASELINE = ''
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DIRECTION = ''
AUDIT_SOURCE = ''
AUDIT_MAP = []
WORDING_FIXES = [dict(key='0p5B', wrong='', corrected='51', evidence='1,840,128 / 501,983,640 = 0.3666%', p='P2'), dict(key='tri_below_lookup', wrong='tri', corrected='tri', evidence='', p='P3'), dict(key='single_dilution', wrong='single', corrected='single', evidence='A2 55/288 vs A0 86/288, z=-3.00', p='P4'), dict(key='compo_improve', wrong='compo', corrected='compo', evidence='A2 94/768 vs A0 38/768, z=+5.10', p='P6'), dict(key='joint_arm', wrong='A3', corrected='A3 dominated_by=A2/A1', evidence='A3 single 37/288', p='P7')]
INPUT_PRIOR = dict(name='', target='', root_cause_corrected='tied embedding /**** xtoken (0/16) io_only', channels=(dict(name='thermometer', dim=(0, 64), formula='row[i]=scale if v>=i else 0 FR1', note='FR1'), dict(name='bit_decomposition', dim=(64, 70), formula='row[64+i]=scale_bit*((v>>i)&1), i=0..5MOD=64  6 bit', note='48..63  0..15'), dict(name='log2_scale', dim=(70, 78), formula='row[70+j]=scale_log*log2(1+v)/6 * w_j8', note=''), dict(name='numeric_position', dim=(78, 86), formula='row[78+j]=scale_pos*(v/63)8', note='')), zero_parameters=True, deterministic=True, applies_to_all_v=True, invariant_note='v[0,63]  x[48,63]//oodk=256 86  170  0FR1', tied_embedding_honesty='tied embedding4.1 ****')
DIGIT_CONSISTENCY = dict(name='optimizer.step', why='/diff_probe  max||=0', effect_on_output='tied hidden state', impl='step  install_input_prior(model)  hook', honest='****io_only')
OOD_EXPANSION = dict(constraint='', subsets=(dict(name='ood_single', formula='OOD_X(16) × BASE_CONCEPTS(6)', n=96, note='FR1'), dict(name='ood_pair', formula='OOD_X(16) × HELD_OUT_PAIRS(16)', n=256, note='OOD'), dict(name='ood_triple', formula='OOD_X(16) × HELD_OUT_TRIPLES(22)', n=352, note='')), main_set='ood_expanded', main_n=96 + 256 + 352, min_n_required=512, by_concept=True, by_concept_note='P12 6  ood_singleHALVE (y[24,31])', leakage='', honesty='ood FR1/FR1  ood=96FR1 ood_expanded=704 /****ood_single(96,)  ood_expanded(704,)')
POWER_ANALYSIS = dict(method='z vs  p0=1/64 n  80% power  p1', p0=RANDOM_BASELINE, alpha=0.05, z_alpha=1.95996, z_beta=0.8416, sets=[dict(n=96, label='FR1 ood(96)', note='n=96 4(0.0625)  6/96z3.7'), dict(n=704, label='FR1 ood_expanded(704)', note='n=704 11  7.33min detectable p1  stats')], honesty='power ****704')
ABLATIONS = {'C0_baseline': dict(prior='thermometer', digit_freeze=False, head='ce', steps=300, curriculum='single_only', main_decode='ce', role='FR1/FR1 thermometer  FR1 A0', improvements=[], probe_4_1=False), 'C1_prior_trainable': dict(prior='log2bit', digit_freeze=False, head='ce', steps=300, curriculum='single_only', main_decode='ce', role='4.1 ****', improvements=['input_prior'], probe_4_1=True), 'C2_prior_frozen': dict(prior='log2bit', digit_freeze=True, head='ce', steps=300, curriculum='single_only', main_decode='ce', role='4.1  + /', improvements=['input_prior', 'digit_consistency'], probe_4_1=True), 'C3_input_hybrid': dict(prior='input_hybrid', digit_freeze=True, head='ce', steps=300, curriculum='single_only', main_decode='ce', role='4.1  HybridCodec (r,q)  +', improvements=['input_prior_hybrid', 'digit_consistency'], probe_4_1=True)}
ABLATION_ORDER = ('C0_baseline', 'C1_prior_trainable', 'C2_prior_frozen', 'C3_input_hybrid')
STEPS_NORM = dict(H0='A0 300  single_only C0_baseline', H1='FR1  3  300  = 900  staged', purpose='FR1 A2  3003  single (z=-3.0) 900  single', honest='FR1 4.1')
CURRICULUM = dict(seed=SEED, mechanism_steps0=CURRICULUM2['stage0_steps_mechanism'], steps_norm_total=900, lr=CURRICULUM2['lr_mechanism'], batch=CURRICULUM2['batch'], eval_batch=64, cap=None, train_scope='io_only', optimizer='adam', train_ordered=CURRICULUM2['train_ordered'], digit_scale=CURRICULUM2['digit_scale'], omp_threads=CURRICULUM2['omp_threads'], eval_include=('single', 'compo', 'tri', 'ood_single', 'ood_pair', 'ood_triple', 'ood_expanded', 'intermediate_2step', 'analogy'), gate_scope='mechanism_only')
GATE2 = dict(version='2.0', scope='mechanism_only', description='', statistical_method='', learnable=dict(rule='', method='one_prop_z_vs_p0(86,288,1/64)  ci_lower_above_p0', note=''), power_ok=dict(rule='ood_expanded  n>=512  cap=None', min_ood_n=OOD_EXPANSION['min_n_required'], expected_n=OOD_EXPANSION['main_n']), ood_gate=dict(rule='4.1 (C1/C2/C3)  ood_expanded(b) (one_prop_z, ci_lower>p0)(c)  ood_single(96,)  C0', candidates=('C1_prior_trainable', 'C2_prior_frozen', 'C3_input_hybrid'), note='704 ood_single'), no_regression=dict(rule='ood  single/compo  C0', sets=('single', 'compo')), weights_really_updated=True, multiple_comparisons=dict(rule='vs C0/(intermediate/analogy/isotonic)', honesty='FR1'), rule='pass_ = learnable AND power_ok AND ood_gate AND no_regression AND weights_updated', promotion='', carryover_from_dev3='')
HONEST_BOUNDARIES = []
ACHIEVED_CANDIDATE = ['', '', '4.1 log+++', '', '4.2 tri  2-step  / 4.7  / 4.3 isotonic', '', '']
DESIGN_INVARIANTS = {}

def gate2_fingerprint():
    blob = json.dumps(GATE2, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()

def spec_report():
    return dict(build=BUILD, codename=CODENAME, baseline=BASELINE, user_direction=USER_DIRECTION, audit_source=AUDIT_SOURCE, audit_map=AUDIT_MAP, wording_fixes=WORDING_FIXES, input_prior=INPUT_PRIOR, digit_consistency=DIGIT_CONSISTENCY, ood_expansion=OOD_EXPANSION, power_analysis=POWER_ANALYSIS, ablations=ABLATIONS, ablation_order=list(ABLATION_ORDER), steps_norm=STEPS_NORM, curriculum=CURRICULUM, gate2=GATE2, gate2_fingerprint=gate2_fingerprint(), achieved_candidate=ACHIEVED_CANDIDATE, honest_boundaries=HONEST_BOUNDARIES, design_invariants=DESIGN_INVARIANTS, dev2_baseline_numbers=DEV2_BASELINE)
