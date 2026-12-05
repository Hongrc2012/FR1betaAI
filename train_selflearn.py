import argparse
import json
import os
import time
import torch
from fr1_spec import SEED, BASE_CONCEPTS, NOVEL_CONCEPTS, CONCEPT_ID, CURRICULUM
from fr1_concepts import ConceptCorpus, init_structured_digits, exact_match, ids_from_samples
from fr1_scale import instantiate
from fr1_continual import ContinualLearner
from fr1_online import OnlineLearner
ROOT = os.path.dirname(os.path.abspath(__file__))
SET_KEYS = ('single', 'compo', 'tri', 'ood', 'novel', 'novel_b2')

def build_base_model(ckpt_path=None, device='cpu'):
    inst = instantiate('mechanism', seed=SEED, device=device)
    model = inst['model']
    src = ckpt_path or os.path.join(ROOT, 'uai_reason_fr1base.pt')
    if os.path.exists(src):
        blob = torch.load(src, map_location='cpu', weights_only=False)
        model.load_state_dict(blob['state'])
        loaded = os.path.basename(src)
        trained = bool(blob.get('info', {}).get('steps', 0)) or bool(blob.get('info', {}).get('trained', False))
    else:
        loaded = 'fresh (no checkpoint)'
        trained = False
    if not trained:
        init_structured_digits(model, mode='thermo', scale=0.1)
    model.eval()
    return (model, dict(loaded_from=loaded, params=model.param_count(), trained_base=trained))

def eval_core(model, corpus, cap=256):
    return {k: round(exact_match(model, corpus.eval[k], cap=cap)['acc'], 4) for k in SET_KEYS}

def run_continual(model, corpus, epochs=3, batch=32, rank=16, lr=0.005, device='cpu', verbose=True):
    torch.manual_seed(SEED)
    before = eval_core(model, corpus)
    learner = ContinualLearner(model, rank=rank, lr=lr, device=device)
    inject_log = []
    for name in NOVEL_CONCEPTS:
        cid = CONCEPT_ID[name]
        samples = [s for s in corpus.novel_train if s['ops'] == (name,)]
        t0 = time.time()
        rec = learner.inject(cid, samples, epochs=epochs, batch=batch)
        rec['concept'] = name
        rec['sec'] = round(time.time() - t0, 2)
        inject_log.append(rec)
        if verbose:
            print('  inject', name, 'loss', rec['loss_first'], '->', rec['loss_last'], 'updates', rec['n_updates'], flush=True)
    after = {k: round(v['acc'], 4) for k, v in learner.eval_all(corpus, names=SET_KEYS).items()}
    base_before = [before[k] for k in ('single', 'compo', 'tri', 'ood')]
    base_after = [after[k] for k in ('single', 'compo', 'tri', 'ood')]
    report = dict(method='ContinualLearner (adapter injection, frozen core)', epochs=epochs, rank=rank, lr=lr, adapter_params=learner.n_adapter_params(), before=before, after=after, injections=inject_log, base_knowledge_before=round(sum(base_before) / len(base_before), 4), base_knowledge_after=round(sum(base_after) / len(base_after), 4), forgetting=round(sum(base_before) / len(base_before) - sum(base_after) / len(base_after), 4), novel_gain=round(after['novel'] - before['novel'], 4))
    return (learner, report)

def run_online(model, corpus, strategy, steps=60, lr=0.001, device='cpu', verbose=True):
    torch.manual_seed(SEED)
    before = eval_core(model, corpus)
    learner = OnlineLearner(model, corpus, strategy=strategy, lr=lr, device=device, seed=SEED, optimizer='sgd', train_scope='io_only')
    if strategy == 'ewc':
        learner.compute_ewc()
    stream = corpus.stage1_stream(steps=steps, novel='NEG', include_pairs=False, seed=SEED)
    p_before = learner.probe()
    rng = __import__('random').Random(SEED + 7)
    for st in stream:
        replay = None
        if strategy == 'replay':
            replay = learner.replay_batch(len(st['samples']), rng=rng)
        learner.step(st['samples'], replay_samples=replay)
    p_after = learner.probe()
    updated = OnlineLearner.diff_probe(p_before, p_after)
    after = eval_core(model, corpus)
    info = learner.info()
    report = dict(method='OnlineLearner', strategy=strategy, steps=steps, lr=lr, train_scope='io_only', n_trainable=info['n_trainable'], n_total=info['n_total'], trainable_frac=info['trainable_frac'], loss_first=round(learner.loss_hist[0], 5), loss_last=round(learner.loss_hist[-1], 5), before=before, after=after, weights_really_updated=bool(updated['weights_really_updated']), max_abs_delta=round(updated['max_abs_delta'], 8), n_tensors_changed=updated['n_tensors_changed'], forgetting=round(sum((before[k] for k in ('single', 'compo', 'tri', 'ood'))) / 4 - sum((after[k] for k in ('single', 'compo', 'tri', 'ood'))) / 4, 4), novel_gain=round(after['novel'] - before['novel'], 4))
    if verbose:
        print('  online', strategy, 'loss', report['loss_first'], '->', report['loss_last'], 'novel', before['novel'], '->', after['novel'], 'updated', report['weights_really_updated'], flush=True)
    learner.close()
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='base model checkpoint (.pt)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default='selflearn_results.json')
    args = ap.parse_args()
    torch.set_num_threads(4)
    report = dict(build='FR1beta107', task='pure-CPU self-learning (built-in continual + online modules)', device=args.device, torch_version=torch.__version__, cuda_available=torch.cuda.is_available(), seed=SEED)
    print('[1/2] ContinualLearner: adapter injection of NOVEL concepts', flush=True)
    model, base_info = build_base_model(args.ckpt, args.device)
    report['base_model'] = base_info
    corpus = ConceptCorpus(seed=SEED)
    cont_model, cont_report = run_continual(model, corpus, device=args.device)
    report['continual'] = cont_report
    torch.save(dict(info=dict(method='continual', report=cont_report), adapter_state={'n_params': cont_report['adapter_params']}), os.path.join(ROOT, 'continual_adapters.pt'))
    print('[2/2] OnlineLearner: naive / replay / EWC on stage-1 stream', flush=True)
    online = {}
    for strategy in ('naive', 'replay', 'ewc'):
        m, _ = build_base_model(args.ckpt, args.device)
        online[strategy] = run_online(m, ConceptCorpus(seed=SEED), strategy, device=args.device)
    report['online'] = online
    out_path = os.path.join(ROOT, args.out)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print('[OK] ->', out_path, flush=True)
    return report
if __name__ == '__main__':
    main()
