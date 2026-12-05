import argparse
from fr1_mm import MultimodalReasoner
from train_mm import evaluate, make_batch, make_vocab

def load(path):
    model, info = MultimodalReasoner.load_checkpoint(path)
    model.eval()
    return (model, info)

def scenario(model, codes, values, n_entity, idx, label):
    batch = make_batch(codes, values, n_entity, batch=idx + 1, missing=0.0, seed=1000)
    batch = dict(text=batch['text'][idx:idx + 1], image=batch['image'][idx:idx + 1], entity=batch['query_code'][idx:idx + 1])
    fast = model.reason(**batch, mode='fast')
    deep = model.reason(**batch, mode='deep')
    return dict(case=label, fast_answer=int(fast['answer'].argmax(-1)[0]), fast_decision=fast['final_decision'], deep_answer=int(deep['answer'].argmax(-1)[0]), deep_decision=deep['final_decision'], n_loops=deep['n_loops'], sufficiency=round(float(deep['sufficiency'][0]), 4), agent_call=deep['agent_call'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/tmp/mm_trained.pt')
    ap.add_argument('--epochs', type=int, default=150)
    args = ap.parse_args()
    model, info = load(args.ckpt)
    codes, values = make_vocab(12, seed=0)
    n_entity = 12
    report = evaluate(model, codes, values, n_entity, seed=999)
    print('build', info['build'], 'params', info['param_count'])
    print('eval', report)
    for style, name in ((None, 'default'), ([1.0, 1.0, 0.2, 0.2, 1.0, 0.0, 0.8, 0.3], 'rigor')):
        batch = make_batch(codes, values, n_entity, batch=1, missing=1.0, seed=777)
        deep = model.reason(text=batch['text'], image=batch['image'], entity=batch['query_code'], style=style, mode='deep')
        print('style', name, 'tone', [round(float(x), 3) for x in deep['tone'][0]], 'decision', deep['final_decision'], 'agent', deep['agent_call'])
if __name__ == '__main__':
    main()
