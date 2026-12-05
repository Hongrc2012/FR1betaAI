import json
import os
import torch
from fr1_spec import SEED
from fr1_experiment import EXPERIMENT, OUT_DIR
from fr1_concepts import ConceptCorpus, ids_from_samples, match_from_logits
from fr1_scale import instantiate
from fr1_runtime import DECODE_MODE, DECODE_FNS
from fr1_runtime_base import init_runtime, resolve_checkpoint, normalize_info
CKPT = os.path.join(OUT_DIR, 'uai_reason_fr1_stage0.pt')

def load_model(path=CKPT):
    resolved = resolve_checkpoint(path)
    b = torch.load(resolved, map_location='cpu', weights_only=False)
    m = instantiate('mechanism', seed=SEED)['model']
    m.load_state_dict(b['state'])
    m.eval()
    return (m, normalize_info(b.get('info')))

def numeric_demo(n=32, path=CKPT):
    model, info = load_model(path)
    corpus = ConceptCorpus(seed=SEED)
    samples = corpus.single_train[:n]
    ids = ids_from_samples(samples).to('cpu')
    ys = torch.tensor([int(s['y']) for s in samples])
    with torch.no_grad():
        lg = model.forward(ids, ordered=EXPERIMENT['train_ordered'])['logits']
        sep_logits = lg[:, -3, :]
    acc = match_from_logits(sep_logits, ys)
    return dict(ablation=info['ablation'], decode_mode=DECODE_MODE, decode_function=DECODE_FNS[DECODE_MODE], n=len(samples), correct=int(round(acc * len(samples))), acc=round(acc, 6))

def verify():
    demo = numeric_demo()
    return dict(numeric_demo=demo, forward_ok=demo['n'] > 0)

def main():
    rt = init_runtime(SEED, EXPERIMENT['omp_threads'])
    print('[FR1 infer] OMP=' + str(rt['env_omp']) + ' cuda=' + str(rt['cuda_available']))
    print(json.dumps(verify(), ensure_ascii=False, indent=1))
if __name__ == '__main__':
    main()
