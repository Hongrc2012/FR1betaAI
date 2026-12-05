import math
import time
import torch
from fr1_blueprint import _cfg, tau_schedule_for, analytic_breakdown, empirical_breakdown, BLUEPRINTS
from fr1_lm import Dev1LM
from fr1_spec import VOCAB_SIZE, BUILD, SEED
TARGET_0P5B = 500000000
TARGET_1B = 1000000000
MECH_V = VOCAB_SIZE

def deep_blocks_for(base_cfg, target):
    one = dict(base_cfg)
    one['n_layers'] = 1
    one['tau_schedule'] = tau_schedule_for(1)
    b1 = analytic_breakdown(one)
    cell_per = b1['core_cells']
    inter_per = 2 * base_cfg['d_belief'] * base_cfg['inter_rank'] + 2 * base_cfg['d_belief']
    fixed = b1['total'] - cell_per
    return max(1, int(math.ceil((target - fixed + inter_per) / (cell_per + inter_per))))

def _mechanism_cfg():
    c = dict(BLUEPRINTS['P0_mechanism']['cfg'])
    c['vocab_size'] = MECH_V
    c['max_pos'] = 64
    c['n_layers'] = 4
    c['tau_schedule'] = tau_schedule_for(4)
    return c

def _p1_plan_cfg():
    return dict(BLUEPRINTS['P1_0p5B_plan']['cfg'])

def _carrier_cfg():
    c = _cfg(vocab_size=1024, d=2048, k=256, cr=384, n=1, ir=256, sr=256, cml_r=128, dialog=2, max_pos=256)
    n = deep_blocks_for(c, TARGET_0P5B)
    c['n_layers'] = n
    c['tau_schedule'] = tau_schedule_for(n)
    return c

def _full_vocab_1b_ref():
    c = dict(BLUEPRINTS['P2_1B_plan']['cfg'])
    n = deep_blocks_for(c, TARGET_1B)
    c['n_layers'] = n
    c['tau_schedule'] = tau_schedule_for(n)
    return c
SCALES = {'mechanism': dict(stage='CPU  BP /', cpu_runnable=True, note='d/V 5 /', cfg=_mechanism_cfg()), 'p1_plan': dict(stage='P1', cpu_runnable=False, note='', cfg=_p1_plan_cfg()), 'fr1_0p5B': dict(stage='', cpu_runnable=True, note='', cfg=_carrier_cfg()), 'fr1_1B_ref': dict(stage='1B', cpu_runnable=False, note='V=32K/max_pos=2048N  1B', cfg=_full_vocab_1b_ref())}

def scale_report():
    rows = []
    for name, s in SCALES.items():
        b = analytic_breakdown(s['cfg'])
        rows.append(dict(name=name, stage=s['stage'], cpu_runnable=s['cpu_runnable'], note=s['note'], n_blocks=s['cfg']['n_layers'], d_belief=s['cfg']['d_belief'], embed_rank=s['cfg']['embed_rank'], chaos_rank=s['cfg']['chaos_rank'], vocab_size=s['cfg']['vocab_size'], params=b['total'], params_B=round(b['total'] / 1000000000.0, 5), reaches_0p5B=b['total'] >= TARGET_0P5B, reaches_1B=b['total'] >= TARGET_1B, fp32_GB=round(b['total'] * 4 / 1000000000.0, 3), breakdown=b))
    return dict(build=BUILD, target_0p5B=TARGET_0P5B, target_1B=TARGET_1B, rows=rows, p1_plan_params=next((r['params'] for r in rows if r['name'] == 'p1_plan')), p1_plan_reaches_0p5B=next((r['reaches_0p5B'] for r in rows if r['name'] == 'p1_plan')), carrier_n_blocks=next((r['n_blocks'] for r in rows if r['name'] == 'fr1_0p5B')), ref_1b_n_blocks=next((r['n_blocks'] for r in rows if r['name'] == 'fr1_1B_ref')), honesty='')

def instantiate(name='fr1_0p5B', seed=SEED, device='cpu'):
    cfg = dict(SCALES[name]['cfg'])
    torch.manual_seed(int(seed))
    t0 = time.time()
    model = Dev1LM.from_config(cfg).to(device)
    a = analytic_breakdown(cfg)
    e = empirical_breakdown(model)
    diffs = {k: a[k] - e[k] for k in a if k != 'total' and a[k] != e[k]}
    ok = not diffs and a['total'] == model.param_count()
    return dict(model=model, cfg=cfg, name=name, build_seconds=round(time.time() - t0, 2), params=model.param_count(), analytic=a, empirical=e, diffs=diffs, ok=ok, fp32_GB=round(model.param_count() * 4 / 1000000000.0, 3), reaches_0p5B=model.param_count() >= TARGET_0P5B)

def memory_budget(params):
    w = params * 4
    return dict(weights_GB=round(w / 1000000000.0, 3), grad_GB=round(w / 1000000000.0, 3), adam_GB=round(2 * w / 1000000000.0, 3), train_total_GB=round(4 * w / 1000000000.0, 3), int8_GB=round(params / 1000000000.0, 3), q4_GB=round(params * 0.5 / 1000000000.0, 3), note='=++Adam(m,v)/')

def depth_ladder():
    base = dict(SCALES['fr1_0p5B']['cfg'])
    base['n_layers'] = 1
    base['tau_schedule'] = tau_schedule_for(1)
    rows = []
    for n in (1, 4, 8, 16, 32, SCALES['fr1_0p5B']['cfg']['n_layers'], SCALES['fr1_1B_ref']['cfg']['n_layers']):
        c = dict(base)
        c['n_layers'] = int(n)
        c['tau_schedule'] = tau_schedule_for(int(n))
        b = analytic_breakdown(c)
        rows.append(dict(n_blocks=int(n), params=b['total'], params_B=round(b['total'] / 1000000000.0, 5), reaches_0p5B=b['total'] >= TARGET_0P5B))
    rows.sort(key=lambda r: r['n_blocks'])
    return dict(rows=rows, linear_in_depth=all((rows[i]['params'] - rows[i - 1]['params'] > 0 for i in range(1, len(rows)))))

def forward_speed(name='fr1_0p5B', batch=8, seq=6, steps=2, seed=SEED):
    inst = instantiate(name, seed=seed)
    m = inst['model']
    torch.manual_seed(seed)
    ids = torch.randint(NUM_LO, min(NUM_HI, inst['cfg']['vocab_size']), (batch, seq))
    t0 = time.time()
    for _ in range(int(steps)):
        m.zero_grad(set_to_none=True)
        loss = m.loss_on(ids, ordered=True)
        loss.backward()
    dt = (time.time() - t0) / max(int(steps), 1)
    return dict(name=name, params=inst['params'], batch=batch, seq=seq, sec_per_fwd_bwd=round(dt, 4), est_100_steps_sec=round(dt * 100, 1), loss=float(loss.detach()), build_seconds=inst['build_seconds'], analytic_ok=inst['ok'])
NUM_LO, NUM_HI = (10, 74)
