import argparse
import gc
import os
import time
import torch
from fr1_experiment import BUILD, EXPERIMENT, OUT_DIR, GROUP_PREFIXES, UNFREEZE_PHASES
from fr1_spec import SEED
from fr1_spec_codec import CURRICULUM as CURRICULUM3
from fr1_concepts import ConceptCorpus, init_structured_digits, ids_from_samples
from fr1_scale import instantiate, memory_budget
from fr1_evaluate import evaluate_bundle, baselines_for_bundle, build_eval_bundle, isotonic_from_logits, ALL_SETS, count_match
from fr1_ood import build_expanded_ood, verify_zero_leakage, by_concept_report
from fr1_objectives_base import structure_reference
from fr1_objectives import snapshot_digit_rows, y_position_loss_f1, tied_side_effect_probe_f1, objective_formula_f1
from fr1_unfreeze import LayerwiseUnfreezer
from fr1_online import OnlineLearner
from fr1_staged import staged_stage0_stream
from fr1_runtime_base import init_runtime, DECODE_MODE
ORDER = EXPERIMENT['ablation_order']
CKPT = {k: os.path.join(OUT_DIR, 'uai_reason_fr1_' + k + '_stage0.pt') for k in ORDER}
MAIN_CKPT = os.path.join(OUT_DIR, 'uai_reason_fr1_stage0.pt')

def _hwm_mb():
    try:
        for ln in open('/proc/self/status'):
            if ln.startswith('VmHWM:'):
                return round(int(ln.split(':')[1].strip().split()[0]) / 1024, 1)
    except OSError:
        pass
    return None

def group_name_of(name, groups=None):
    groups = groups or GROUP_PREFIXES
    hits = [g for g, pres in groups.items() if any((name.startswith(pre) for pre in pres))]
    return hits[0] if len(hits) == 1 else None

def full_snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}

def full_diff(before, after):
    rows = {}
    for n in sorted(set(before) & set(after)):
        g = group_name_of(n)
        d = float((before[n] - after[n]).abs().max())
        r = rows.setdefault(g or 'UNMATCHED', dict(n_tensors=0, n_changed=0, max_abs_delta=0.0))
        r['n_tensors'] += 1
        r['n_changed'] += int(d > 0)
        r['max_abs_delta'] = max(r['max_abs_delta'], d)
    return dict(groups={k: dict(n_tensors=v['n_tensors'], n_changed=v['n_changed'], max_abs_delta=round(v['max_abs_delta'], 8)) for k, v in sorted(rows.items())}, n_tensors=len(rows), note='')

class F1Learner:

    def __init__(self, model, corpus, cfg, w0, ref, device='cpu', lam_override=None):
        self.model = model
        self.corpus = corpus
        self.device = device
        self.w0 = w0
        self.ref = ref
        self.objective = cfg['objective']
        self.lam = float(EXPERIMENT['tied_lambda'] if lam_override is None else lam_override) if self.objective == 'ce+tied_cross' else 0.0
        self.grad_clip = float(cfg.get('grad_clip', EXPERIMENT['grad_clip']))
        self.cfg = cfg
        self.unfreezer = LayerwiseUnfreezer(model, mode=cfg['unfreeze'], group_prefixes=GROUP_PREFIXES, phases=UNFREEZE_PHASES, base_lr=float(cfg.get('base_lr', EXPERIMENT['base_lr'])), lr_mode=cfg['lr_mode'], optimizer=str(cfg.get('optimizer', EXPERIMENT['optimizer'])), total_steps=int(cfg['steps']))
        self.unfreezer.apply(0)
        self.current_phase = 0
        self.steps = 0
        self.loss_hist = []
        self.grad_norm_hist = []
        self.phase_log = []
        self.cross_hist = []
        self.ce_hist = []

    @property
    def opt(self):
        return self.unfreezer.opt

    @property
    def n_trainable(self):
        return self.unfreezer.history[-1]['n_trainable']

    @property
    def n_total(self):
        return self.unfreezer.coverage['n_total']

    def _group_loss(self, samples):
        groups = {}
        for s in samples:
            groups.setdefault(len(s['ids']), []).append(s)
        total, n = (0.0, 0)
        parts_acc = dict(ce=0.0, cross=0.0, geometry=0.0)
        for _, g in sorted(groups.items()):
            ids = ids_from_samples(g).to(self.device)
            l, parts = y_position_loss_f1(self.model, ids, ordered=bool(self.cfg.get('train_ordered', EXPERIMENT['train_ordered'])), objective=self.objective, lam=self.lam, w0=self.w0, ref=self.ref)
            total = total + l * len(g)
            n += len(g)
            for k in parts_acc:
                parts_acc[k] += parts[k] * len(g)
        for k in parts_acc:
            parts_acc[k] /= max(n, 1)
        return (total / max(n, 1), n, parts_acc)

    def step(self, samples):
        pi = self.unfreezer.phase_index(self.steps)
        if pi != self.current_phase:
            rec = self.unfreezer.apply(pi)
            if rec:
                self.phase_log.append(dict(step=self.steps, **rec))
            self.current_phase = pi
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        loss, n, parts = self._group_loss(samples)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.grad_clip))
        self.opt.step()
        self.steps += 1
        self.loss_hist.append(float(loss.detach()))
        self.grad_norm_hist.append(gn)
        self.ce_hist.append(parts['ce'])
        self.cross_hist.append(parts['cross'])
        return dict(step=self.steps, loss=float(loss.detach()), n_main=n, grad_norm=gn, phase=pi, parts=parts)

    def probe(self):
        out = {}
        for n, p in self.model.named_parameters():
            flat = p.detach().reshape(-1)
            idx = torch.arange(flat.numel()) if flat.numel() <= 16 else torch.linspace(0, flat.numel() - 1, 16).long()
            out[n] = dict(idx=idx.clone(), val=flat[idx].clone().cpu())
        return out

    def diff_probe(self, before, after):
        return OnlineLearner.diff_probe(before, after)

def make_stream(corpus, p):
    if p['stream'] == 'staged_curriculum':
        return staged_stage0_stream(corpus, steps=p['steps'], batch=p['batch'], seed=SEED, levels=CURRICULUM3['staged_levels'])
    return corpus.stage0_stream(steps=p['steps'], batch=p['batch'], seed=SEED)

def run_ablation(name, plan=None, save=True, device='cpu', verbose=True):
    assert name in EXPERIMENT['ablations'], ':' + str(name)
    a = EXPERIMENT['ablations'][name]
    plan = dict(plan or {})
    p = dict(steps=a['steps'], batch=EXPERIMENT['batch'], eval_batch=EXPERIMENT['eval_batch'], cap=EXPERIMENT['cap'], lr_mode=a['lr_mode'], unfreeze=a['unfreeze'], objective=a['objective'], stream=a['stream'], train_ordered=EXPERIMENT['train_ordered'], digit_scale=EXPERIMENT['digit_scale'], optimizer=EXPERIMENT['optimizer'], grad_clip=EXPERIMENT['grad_clip'])
    p.update(plan)
    t0 = time.time()
    rt = init_runtime(SEED, EXPERIMENT['omp_threads'])
    torch.manual_seed(SEED)
    corpus = ConceptCorpus(seed=SEED)
    inst = instantiate('mechanism', seed=SEED, device=device)
    model, cfg = (inst['model'], inst['cfg'])
    digit_info = init_structured_digits(model, mode='thermo', scale=p['digit_scale'])
    w0 = snapshot_digit_rows(model)
    before_rows = w0.clone()
    ref = structure_reference(mode='thermometer', k=model.tok_low.weight.shape[1], scale=p['digit_scale'], device=device)
    exp = build_expanded_ood()
    leak = verify_zero_leakage(corpus, exp)
    snap_before = full_snapshot(model)
    stream = make_stream(corpus, p)
    if verbose:
        print('=== ' + BUILD + '[' + name + '] ' + a['role'] + ' ===', flush=True)
        print('=' + str(inst['params']) + ' N=' + str(cfg['n_layers']) + ' unfreeze=' + p['unfreeze'] + ' objective=' + p['objective'] + ' λ=' + str(EXPERIMENT['tied_lambda'] if p['objective'] == 'ce+tied_cross' else 0.0) + ' | ' + str(p['steps']) + 'stream=' + p['stream'], flush=True)
    ln = F1Learner(model, corpus, p, w0, ref, device=device)
    p0 = ln.probe()
    ids0 = ids_from_samples(corpus.single_train[:min(32, p['batch'])]).to(device)
    loss_init = float(y_position_loss_f1(model, ids0, ordered=p['train_ordered'], objective=p['objective'], lam=EXPERIMENT['tied_lambda'], w0=w0, ref=ref)[0].detach())
    hist = []
    all_train_samples = []
    for st in stream:
        all_train_samples.extend(st['samples'])
        log = ln.step(st['samples'])
        if (st['step'] + 1) % max(1, p['steps'] // 9) == 0 or st['step'] == p['steps'] - 1:
            hist.append(dict(step=st['step'] + 1, loss=log['loss'], grad_norm=round(log['grad_norm'], 6), ce=round(log['parts']['ce'], 6), cross=round(log['parts']['cross'], 8), phase=log['phase']))
            if verbose:
                print('  [' + str(st['step'] + 1) + '/' + str(p['steps']) + '] loss=' + format(log['loss'], '.6f') + ' ce=' + format(log['parts']['ce'], '.6f') + ' cross=' + format(log['parts']['cross'], '.8f') + ' grad=' + format(log['grad_norm'], '.4f') + ' phase=' + str(log['phase']), flush=True)
    loss_final = float(y_position_loss_f1(model, ids0, ordered=p['train_ordered'], objective=p['objective'], lam=EXPERIMENT['tied_lambda'], w0=w0, ref=ref)[0].detach())
    ev0 = ln.diff_probe(p0, ln.probe())
    full = full_diff(snap_before, full_snapshot(model))
    tied = tied_side_effect_probe_f1(model, all_train_samples, before_rows, w0, ref, objective=p['objective'], lam=EXPERIMENT['tied_lambda'] if p['objective'] == 'ce+tied_cross' else 0.0)
    bundle = build_eval_bundle(corpus)
    counts = evaluate_bundle(model, corpus, device=device, ordered=p['train_ordered'], batch=p['eval_batch'], cap=p['cap'])
    ce_acc = {k: round(v['ce_acc'], 6) for k, v in counts.items()}
    hy_acc = {k: round(v['hybrid_acc'], 6) for k, v in counts.items()}
    sizes = {k: v['n'] for k, v in counts.items()}
    ce_correct = {k: v['ce_correct'] for k, v in counts.items()}

    def _match_fn(samples):
        r = count_match(model, samples, device=device, ordered=p['train_ordered'], batch=p['eval_batch'])
        return dict(correct=r['ce_correct'], n=r['n'])
    by_concept = by_concept_report(_match_fn, exp)
    isotonic = isotonic_from_logits(model, bundle['single'][:512], device=device, ordered=p['train_ordered'], batch=p['eval_batch'])
    grad_norms = [round(x, 6) for x in ln.grad_norm_hist]
    ladder = ln.unfreezer.verify_ladder()
    info = dict(build=BUILD, ablation=name, scale='mechanism', seed=SEED, steps=p['steps'], objective=p['objective'], unfreeze=p['unfreeze'], head='ce', decode_mode=DECODE_MODE, param_count=model.param_count(), cfg=model.config(), optimizer=p['optimizer'], lr_mode=p['lr_mode'], stream=p['stream'], tied_lambda=EXPERIMENT['tied_lambda'])
    model.eval()
    if save:
        payload = dict(info=info, state=model.state_dict())
        torch.save(payload, CKPT[name])
        torch.save(payload, MAIN_CKPT)
    result = dict(build=BUILD, ablation=name, role=a['role'], unfreeze=p['unfreeze'], objective=p['objective'], stream=p['stream'], lr_mode=p['lr_mode'], tied_lambda=EXPERIMENT['tied_lambda'] if p['objective'] == 'ce+tied_cross' else 0.0, objective_formula=objective_formula_f1(p['objective'], EXPERIMENT['tied_lambda']), head='ce', main_decode='ce', cross_decode='hybrid', scale='mechanism', seed=SEED, device=device, params=inst['params'], params_B=round(inst['params'] / 1000000000.0, 6), n_blocks=cfg['n_layers'], d_belief=cfg['d_belief'], analytic_zero_error=inst['ok'], plan=p, runtime=rt, digit_encoding=digit_info, corpus=corpus.report(), ood_leakage=leak, tied_side_effect=tied, baselines=baselines_for_bundle(corpus), phases=ln.phase_log, unfreeze_ladder=ladder, full_weight_diff=full, group_coverage=ln.unfreezer.coverage, stage0=dict(loss_init=loss_init, loss_final=loss_final, loss_hist=hist, grad_norm_first=grad_norms[0] if grad_norms else None, grad_norm_last=grad_norms[-1] if grad_norms else None, grad_norm_max=max(grad_norms) if grad_norms else None, evidence=ev0, ce_correct=ce_correct, ce_acc=ce_acc, hybrid_acc=hy_acc, counts=counts, eval_sizes=sizes, by_concept=by_concept, isotonic=isotonic, n_trainable=ln.n_trainable, n_total=ln.n_total, trainable_frac=round(ln.n_trainable / ln.n_total, 6), ce_final=ln.ce_hist[-1] if ln.ce_hist else None, cross_final=ln.cross_hist[-1] if ln.cross_hist else None), checkpoint=os.path.basename(CKPT[name]) if save else None, decode_mode=DECODE_MODE, memory_hwm_mb=_hwm_mb(), memory_budget=memory_budget(inst['params']), elapsed_sec=round(time.time() - t0, 1))
    if verbose:
        print('  [Stage0] loss ' + format(loss_init, '.4f') + '' + format(loss_final, '.4f') + '=' + str(ev0['weights_really_updated']) + '=' + str(ln.n_trainable) + '/' + str(ln.n_total), flush=True)
        print('[CE ]' + ' '.join((k + '=' + format(ce_acc[k], '.4f') for k in ('single', 'compo', 'tri', 'ood_single', 'ood_expanded'))), flush=True)
        print('  [OK] -> ' + (os.path.basename(CKPT[name]) if save else 'none') + '' + str(result['elapsed_sec']) + 's' + str(result['memory_hwm_mb']) + 'MB', flush=True)
    del ln
    model.zero_grad(set_to_none=True)
    gc.collect()
    return result

def run_mechanism_all(device='cpu', verbose=True):
    out = {}
    for name in ORDER:
        out[name] = run_ablation(name, device=device, verbose=verbose)
        gc.collect()
    return out

def quick_smoke():
    p = dict(steps=6, cap=16, eval_batch=16, batch=16)
    for name in ORDER:
        r = run_ablation(name, plan=p, save=False, verbose=False)
        assert r['stage0']['evidence']['weights_really_updated']
        assert all((k in r['stage0']['ce_acc'] for k in ALL_SETS))
        print('  [quick ' + name + '] OK loss=' + format(r['stage0']['loss_init'], '.3f') + '' + format(r['stage0']['loss_final'], '.3f') + '=' + str(r['stage0']['n_trainable']))
    print('[quick_smoke] 6')
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='mechanism', choices=('mechanism', 'quick'))
    ap.add_argument('--ablation', default=None, choices=ORDER)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    if args.stage == 'quick':
        quick_smoke()
        return
    if args.stage == 'mechanism':
        if args.ablation:
            run_ablation(args.ablation, device=args.device)
        else:
            run_mechanism_all(device=args.device)
        return
if __name__ == '__main__':
    main()
