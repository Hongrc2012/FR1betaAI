import hashlib
import json
import os
from fr1_spec import SEED, RANDOM_BASELINE
from fr1_spec_gate import GATE2, CURRICULUM as CURRICULUM4
BUILD = 'FR1beta107'
CODENAME = ''
BASELINE = ''
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DIRECTION = ''

def rule_fingerprint():
    blob = json.dumps(dict(gate=GATE2, curriculum=CURRICULUM4), sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()
RULE_FINGERPRINT = rule_fingerprint()
RULE_UNCHANGED = 'GATE2  CURRICULUM4'
RULE_NOTE = ''

def hardware_probe():
    import torch
    mem_max = None
    cpu_max = None
    try:
        with open('/sys/fs/cgroup/memory.max') as f:
            v = f.read().strip()
            mem_max = int(v) if v.isdigit() else None
    except OSError:
        pass
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            cpu_max = f.read().strip()
    except OSError:
        pass
    return dict(cuda_available=bool(torch.cuda.is_available()), cuda_device_count=int(torch.cuda.device_count()), cgroup_memory_max_bytes=mem_max, cgroup_cpu_max=cpu_max, cpu_count=os.cpu_count(), torch_version=torch.__version__, source='runtime_probe')
T_MAP = [dict(from_set='ood_single', to_set='ood_expanded', rule='')]
GROUP_PREFIXES = dict(IO=('tok_low.', 'tok_up.', 'pos.', 'out_down.', 'ln.', 'head_bias'), CELL0=('core.cells.0.',), CELL1=('core.cells.1.',), CELL2=('core.cells.2.',), CELL3=('core.cells.3.',), INTER0=('core.inters.0.', 'core.lns.0.'), INTER1=('core.inters.1.', 'core.lns.1.'), INTER2=('core.inters.2.', 'core.lns.2.'), HEAD=('streams.', 'film.', 'cml.'))
UNFREEZE_PHASES = (dict(id='P1_io_top', steps=225, lr=0.0003, add=('IO', 'CELL3', 'INTER2'), note=''), dict(id='P2_mid_high', steps=225, lr=0.0002, add=('CELL2', 'INTER1'), note=''), dict(id='P3_mid_low', steps=225, lr=0.00015, add=('CELL1', 'INTER0'), note='lr'), dict(id='P4_bottom_head', steps=225, lr=0.0001, add=('CELL0', 'HEAD'), note='/FiLM/CML'))
TIED_CROSS = dict(name='tied embedding', observed_dev5_D0=0.2932, formula='L_cross = mean_{v in [48,63]} || (W[NUM_LO+v] - W0[NUM_LO+v]) - (W[NUM_LO+(v&15)] - W0[NUM_LO+(v&15)]) ||_2^2', objective='L = CE(logits[:, -3, :], ids[:, -2]) + lambda * L_cross', pairing='pair(v) = v & 15v[48,63]  pair(v)[0,15]  x', rationale='tied embedding+', zero_new_parameters=True, deterministic_operator=True, same_source_as='FR1 INPUT_PRIOR.bit_decomposition48..63  0..15', dev5_gram_item_kept_as_reference=True)
EXPERIMENT = dict(id='f1_progressive_unfreeze_long_budget', question='+  lr + 900 / tied', scope='mechanism_only', mechanism_params=1932432, carrier_0p5B_params=501983640, seed=SEED, base_steps=CURRICULUM4['mechanism_steps0'], total_steps=900, phase_steps=225, base_lr=CURRICULUM4['lr'], lr_ladder=tuple((p['lr'] for p in UNFREEZE_PHASES)), batch=CURRICULUM4['batch'], eval_batch=CURRICULUM4['eval_batch'], cap=None, optimizer=CURRICULUM4['optimizer'], grad_clip=1.0, train_ordered=CURRICULUM4['train_ordered'], digit_scale=CURRICULUM4['digit_scale'], omp_threads=CURRICULUM4['omp_threads'], data_stream='stage0_single_only', main_set='ood_expanded', historical_anchor_set='ood_single', random_baseline=RANDOM_BASELINE, baseline_ablation='A0_anchor', budget_control_ablation='A1_budget', candidates=('A2_naive_long', 'A3_staged', 'A4_staged_tied'), history_reference_only=('A5_steps_norm',), tied_lambda=100.0, tied_lambda_calibration=dict(method='', path_a='lambda_calibration_f1.json900  CE-onlymean(CE)=2.013604 / mean(L_cross)=0.00060879_raw=330.7562clip  100.0', path_b='lambda_scan_f1.json150   5CE 10%  L_cross 30%100.0CE  +0.137% 48.954%', chosen=100.0, scan_range=[0.0, 3.0, 10.0, 30.0, 100.0], no_eval_metrics_used=True, note='evaluate_bundle / count_match /by_concept single/compo/tri/oodexperiment_f1.lock  EXPERIMENT'), group_prefixes=GROUP_PREFIXES, unfreeze_phases=[dict(p) for p in UNFREEZE_PHASES], ablations=dict(A0_anchor=dict(unfreeze='io_only', steps=300, lr_mode='base', objective='ce', stream='single_only', role='D0  FR1 D0_io_only'), A1_budget=dict(unfreeze='io_only', steps=900, lr_mode='base', objective='ce', stream='single_only', role='D0  900  FR1 4.5'), A2_naive_long=dict(unfreeze='all', steps=900, lr_mode='ladder', objective='ce', stream='single_only', role='+  lr  + 900'), A3_staged=dict(unfreeze='staged', steps=900, lr_mode='ladder', objective='ce', stream='single_only', role='T1/T2  +  lr +'), A4_staged_tied=dict(unfreeze='staged', steps=900, lr_mode='ladder', objective='ce+tied_cross', stream='single_only', role='T4 A3 + lambdaL_cross  tied'), A5_steps_norm=dict(unfreeze='io_only', steps=900, lr_mode='base', objective='ce', stream='staged_curriculum', role='')), ablation_order=('A0_anchor', 'A1_budget', 'A2_naive_long', 'A3_staged', 'A4_staged_tied', 'A5_steps_norm'), gate_rule_ref=dict(fingerprint=RULE_FINGERPRINT, statistical_method=GATE2['statistical_method'], rule=GATE2['rule'], learnable=GATE2['learnable']['rule'], power_ok=GATE2['power_ok']['rule'], ood_gate=GATE2['ood_gate']['rule'], no_regression=GATE2['no_regression']['rule'], weights_really_updated=GATE2['weights_really_updated']), multiple_comparisons=GATE2['multiple_comparisons']['rule'], diagnose_not_in_verdict=True, verdict_baseline='A0_anchor', attribution_note='D0 A1_budget io_only', discipline='seed=0  +  thermometer  +  single_onlyA5  D1/D2/D3 checkpointfingerprint  fingerprint', promotion='')
HONEST_BOUNDARIES = ['1932432 0.5B/1B', 'GPU  CPU  1B', 'decode_mode']
DESIGN_INVARIANTS = dict(attention=False, kv_cache=False, transformer=False, head='low-rank tied embedding', position='absolute embedding', recurrence='O(S*d) state independent of sequence length')
CODE_AUDIT = ['spec_report/route_b_decision', 'gguf', 'GGUF', 'MultiStreamBelief.scatter', 'TieredMemory.write', 'DynamicsFiLM.phase_w  style_dim', 'effective_r  tau', 'ordered', '']
BASE_MODULES = ()
F1_MODULES = ()

def experiment_fingerprint():
    blob = json.dumps(EXPERIMENT, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()

def spec_report():
    return dict(build=BUILD, codename=CODENAME, baseline=BASELINE, user_direction=USER_DIRECTION, rule_fingerprint=RULE_FINGERPRINT, rule_unchanged=RULE_UNCHANGED, rule_note=RULE_NOTE, experiment_fingerprint=experiment_fingerprint(), hardware_probe=hardware_probe(), t_map=T_MAP, group_prefixes=GROUP_PREFIXES, unfreeze_phases=UNFREEZE_PHASES, tied_cross=TIED_CROSS, experiment=EXPERIMENT, honest_boundaries=HONEST_BOUNDARIES, design_invariants=DESIGN_INVARIANTS, code_audit=CODE_AUDIT, base_modules=BASE_MODULES, f1_modules=F1_MODULES)
