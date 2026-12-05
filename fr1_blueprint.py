import math
import os
import torch
torch.set_num_threads(4)
from fr1_stream_lm import Beta1LM
from fr1_chaos import R_EDGE
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD = 'FR1beta107'
PLAN_1B_TARGETS = dict(d_belief=2048, d_mean=2048, d_h2=1024, mem_slots=128, chaos_rank=384, n_blocks=10, vocab_size=32768, embed_rank=256, cml_rank=128, dialog_steps=2, max_pos=2048)
PLAN_BASELINE = 'P0_mechanism'
RANK_RATIO = 0.1875
ROUTE_B_GATE = dict(p2_1b_results_available=None, domain_controllable_explainable_ge_baseline=None, only_lethal_gap_is_coherence=None)

def tau_schedule_for(n_blocks):
    roles = (0.0, -0.3, 0.2)
    return [float(roles[i % len(roles)]) for i in range(int(n_blocks))]

def _cfg(vocab_size, d, k, cr, n, ir, sr, cml_r, dialog, max_pos, style_dim=8, n_streams=4, n_task=3, cml_gain=0.1, lam_gain=0.15, pad_id=0, bos_id=2, eos_id=3):
    return dict(vocab_size=int(vocab_size), d_belief=int(d), embed_rank=int(k), max_pos=int(max_pos), chaos_rank=int(cr), n_layers=int(n), tau_schedule=tau_schedule_for(n), inter_rank=int(ir), stream_rank=int(sr), n_streams=int(n_streams), n_task=int(n_task), cml_rank=int(cml_r), cml_gain=float(cml_gain), dialog_steps=int(dialog), style_dim=int(style_dim), pad_id=int(pad_id), bos_id=int(bos_id), eos_id=int(eos_id), lam_gain=float(lam_gain), r_base=float(R_EDGE))
BLUEPRINTS = {'P0_mechanism': dict(stage='P0 CPU', cpu_runnable=True, note='k=256 + n_blocks=4 + dialog_steps=2', cfg=_cfg(vocab_size=2048, d=256, k=256, cr=128, n=4, ir=64, sr=64, cml_r=64, dialog=2, max_pos=256)), 'P1_0p5B_plan': dict(stage='', cpu_runnable=False, note='d=1024,k=128,N=4,V=16K', cfg=_cfg(vocab_size=16384, d=1024, k=128, cr=192, n=4, ir=128, sr=128, cml_r=64, dialog=2, max_pos=1024)), 'P2_1B_plan': dict(stage='P2 1B GPU', cpu_runnable=False, note='~1.0B', cfg=_cfg(vocab_size=32768, d=2048, k=256, cr=384, n=10, ir=256, sr=256, cml_r=128, dialog=2, max_pos=2048))}

def _deep_blocks_for_1b():
    base = dict(BLUEPRINTS['P2_1B_plan']['cfg'])
    one = dict(base)
    one['n_layers'] = 1
    one['tau_schedule'] = tau_schedule_for(1)
    b1 = analytic_breakdown(one)
    cell_per = b1['core_cells']
    inter_per = 2 * base['d_belief'] * base['inter_rank'] + 2 * base['d_belief']
    fixed = b1['total'] - cell_per
    return max(1, int(math.ceil((1000000000 - fixed + inter_per) / (cell_per + inter_per))))
BLUEPRINTS['P2_1B_deep'] = dict(stage='P2 1B  O(dk)', cpu_runnable=False, note='N=8~12  1B O(dk)8.6Md/k/rank/V  N  1B', cfg=None)

def deep_blueprint():
    if BLUEPRINTS['P2_1B_deep']['cfg'] is None:
        n = _deep_blocks_for_1b()
        c = dict(BLUEPRINTS['P2_1B_plan']['cfg'])
        c['n_layers'] = n
        c['tau_schedule'] = tau_schedule_for(n)
        BLUEPRINTS['P2_1B_deep']['cfg'] = c
        BLUEPRINTS['P2_1B_deep']['n_blocks_for_1b'] = n
    return BLUEPRINTS['P2_1B_deep']

def analytic_breakdown(cfg):
    V = int(cfg['vocab_size'])
    d = int(cfg['d_belief'])
    k = int(cfg['embed_rank'])
    P = int(cfg['max_pos'])
    cr = int(cfg['chaos_rank'])
    N = int(cfg['n_layers'])
    ir = int(cfg['inter_rank'])
    S = int(cfg['n_streams'])
    sr = int(cfg['stream_rank'])
    T = int(cfg['n_task'])
    sd = int(cfg['style_dim'])
    cml = int(cfg['cml_rank'])
    p = {}
    p['embed'] = V * k + k * d + P * d
    p['streams'] = S * d + 2 * S * d * sr + ((d + 2 + T) * S + S) + 2 * d * sr + 2 * d
    p['core_cells'] = N * (11 * cr * d + 3 * cr + 4 * d)
    p['core_inters'] = (N - 1) * (2 * d * ir + 2 * d)
    p['film'] = 3 * d * sd + 3 * d
    p['cml'] = 2 * d * cml + d
    p['out_head'] = d * k + V + 2 * d
    p['total'] = sum((v for key, v in p.items()))
    return p

def fullrank_equivalent(cfg):
    d = int(cfg['d_belief'])
    N = int(cfg['n_layers'])
    cd = d
    per_cell_full = 3 * ((d + cd) * d + d) + (d + cd) * d + cd * d
    core = N * per_cell_full + (N - 1) * d * d
    low = analytic_breakdown(cfg)['core_cells'] + analytic_breakdown(cfg)['core_inters']
    return dict(core_fullrank=core, core_lowrank=low, compression_ratio=round(core / max(low, 1), 2), note='O(dk)  O(d) 1B  d')

def rank_ratio(cfg):
    return round(int(cfg['chaos_rank']) / int(cfg['d_belief']), 4)
_PREFIX_GROUP = (('embed', ('tok_low.', 'tok_up.', 'pos.')), ('streams', ('streams.',)), ('core_cells', ('core.cells.',)), ('core_inters', ('core.inters.', 'core.lns.')), ('film', ('film.',)), ('cml', ('cml.',)), ('out_head', ('ln.', 'out_down.', 'head_bias')))

def empirical_breakdown(model):
    out = {g: 0 for g, _ in _PREFIX_GROUP}
    for name, t in model.named_parameters():
        hit = None
        for g, prefixes in _PREFIX_GROUP:
            if any((name.startswith(p) for p in prefixes)):
                hit = g
                break
        if hit is None:
            raise AssertionError(f': {name}')
        out[hit] += int(t.numel())
    out['total'] = sum((v for k, v in out.items() if k != 'total'))
    return out

def verify_analytic(cfg=None):
    cfg = cfg or BLUEPRINTS['P0_mechanism']['cfg']
    torch.manual_seed(0)
    model = Beta1LM.from_config(cfg)
    a, e = (analytic_breakdown(cfg), empirical_breakdown(model))
    diffs = {k: a[k] - e[k] for k in a if a[k] != e[k]}
    return dict(ok=not diffs and a['total'] == model.param_count(), analytic=a, empirical=e, diffs=diffs, model_param_count=model.param_count())

def depth_ladder(base_name='P2_1B_plan', depths=(1, 4, 8, 10, 12, 24, 48, 96, 102)):
    base = dict(BLUEPRINTS[base_name]['cfg'])
    rows = []
    for n in depths:
        c = dict(base)
        c['n_layers'] = int(n)
        c['tau_schedule'] = tau_schedule_for(n)
        b = analytic_breakdown(c)
        rows.append(dict(n_blocks=int(n), params=b['total'], params_M=round(b['total'] / 1000000.0, 3), params_B=round(b['total'] / 1000000000.0, 4), core_cells=b['core_cells'], core_share=round(b['core_cells'] / b['total'], 4), rank_ratio=rank_ratio(c)))
    return rows

def edge_budget(param_count, rag_docs=100000, rag_dim=256, rag_store='int8', embed_model_params=80000000.0, state_d=None, n_streams=4):
    P = float(param_count)
    model = {'float32': dict(bytes_per_param=4.0, GB=round(P * 4 / 1000000000.0, 3), GiB=round(P * 4 / 1024 ** 3, 3)), 'INT8': dict(bytes_per_param=1.0, GB=round(P / 1000000000.0, 3), GiB=round(P / 1024 ** 3, 3)), 'Q4': dict(bytes_per_param=0.5, GB=round(P * 0.5 / 1000000000.0, 3), GiB=round(P * 0.5 / 1024 ** 3, 3))}
    bytes_per = {'float16': 2.0, 'float32': 4.0, 'int8': 1.0}[rag_store]
    vec_bytes = rag_docs * rag_dim * bytes_per
    emb_bytes = embed_model_params * 0.5
    buf_bytes = 8 * (rag_dim or 256) * 4 + rag_docs * 4
    rag_total = vec_bytes + emb_bytes + buf_bytes
    state = (state_d or 0) * n_streams * 4
    return dict(param_count=int(P), model=model, rag=dict(n_docs=rag_docs, dim=rag_dim, store=rag_store, vector_store_MB=round(vec_bytes / 1000000.0, 2), embedding_model_params=int(embed_model_params), embedding_Q4_MB=round(emb_bytes / 1000000.0, 2), retrieval_buffer_MB=round(buf_bytes / 1000000.0, 2), rag_total_MB=round(rag_total / 1000000.0, 2)), recurrent_state=dict(bytes=int(state), note='KV cache O(Sd)  n'), total_Q4_plus_RAG_GB=round((P * 0.5 + rag_total) / 1000000000.0, 3), caveat='RAG /1B  1B Q4 +  RAG2~3B 5B')

def route_b_decision():
    g = ROUTE_B_GATE if isinstance(ROUTE_B_GATE, dict) else {}
    keys = ('p2_1b_results_available', 'domain_controllable_explainable_ge_baseline', 'only_lethal_gap_is_coherence')
    names = ('P2  1B', '++  1B Mamba', '/')
    conditions = [(n, g.get(k)) for n, k in zip(names, keys)]
    met = all((v is True for _, v in conditions))
    return dict(decision='B Mamba' if met else 'A', conditions=[dict(name=n, status='' if v is True else '/' if v is None else '') for n, v in conditions], note='P0  GPU 50M~100M token1B    AMamba')
