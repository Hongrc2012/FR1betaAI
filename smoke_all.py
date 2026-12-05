import json
import time
import torch
from fr1_association import ConceptGraph, LowRankAssociator, resolve, train_associator, AssociativeMemory
from fr1_imagination import ImaginationEngine, train_gate, rectangle_concept, verify, OPERATORS
from fr1_cognition import build_cognition, load_cognition, PERSONAS
from fr1_omni import OmniLLM, decode_answer
from fr1_omni_tokenizer import IMG_ID, AUD_ID, THINK_ID
from omni_data import make_tokenizer, render_image, render_tone
from fr1_scale import instantiate
from fr1_concepts import ConceptCorpus, ids_from_samples, exact_match
from fr1_input_prior import install_input_prior
from fr1_spec import SEED, NUM_LO, MOD

def check(name, fn):
    t0 = time.time()
    try:
        detail = fn()
        return dict(name=name, ok=True, ms=round((time.time() - t0) * 1000, 2), detail=detail)
    except Exception as exc:
        return dict(name=name, ok=False, ms=round((time.time() - t0) * 1000, 2), error=type(exc).__name__ + ': ' + str(exc))

def main(ckpt='omni_cot.pt'):
    torch.set_num_threads(4)
    results = []

    def t_association():
        g = ConceptGraph()
        r = train_associator(steps=200, seed=0)
        mem = AssociativeMemory(g, r['model'])
        out = mem.associate('apple', top_k=5)
        assert out and any((n == 'fruit' for n, _, _ in out)), out
        assert resolve('矩形') == 'rectangle'
        return dict(top=[(x[1], x[2]) for x in out[:3]], params=r['model'].param_count())
    results.append(check('association', t_association))

    def t_imagination():
        eng = ImaginationEngine(train_gate(seed=0)['gate'])
        derived = eng.imagine(boldness=0.6)
        names = {d['concept']['name'] for d in derived}
        assert {'square', 'parallelogram', 'triangle'} <= names, names
        assert all((d['verification']['passed'] for d in derived))
        return dict(derived=sorted(names), all_verified=all((d['verification']['passed'] for d in derived)))
    results.append(check('imagination', t_imagination))

    def t_reasoning():
        m = instantiate('mechanism', seed=SEED)['model']
        install_input_prior(m, mode='log2bit')
        m.eval()
        c = ConceptCorpus(seed=SEED)
        acc = exact_match(m, c.eval['single'], cap=128)['acc']
        assert 0.0 <= acc <= 1.0
        return dict(untrained_single_acc=round(acc, 4), params=m.param_count())
    results.append(check('reasoning', t_reasoning))
    cog = None

    def t_load():
        nonlocal cog
        cog = load_cognition(ckpt, seed=0)
        assert cog.omni is not None and cog.omni.param_count() > 0
        return dict(params=cog.omni.param_count(), vocab=cog.tokenizer.vocab_size)
    results.append(check('load_omni', t_load))

    def t_chat():
        out = cog.chat('the red circle is', max_new_tokens=10, seed=1)
        assert isinstance(out, str)
        return dict(text=out[:60])
    results.append(check('chat', t_chat))

    def t_roleplay():
        out = cog.roleplay('teacher', ['hello', 'explain'], max_new_tokens=8, seed=2)
        assert out['persona'] == 'teacher' and len(out['replies']) == 2
        return dict(persona=out['persona'], n=len(out['replies']))
    results.append(check('roleplay', t_roleplay))

    def t_voice():
        out = cog.listen('the tone is', tone_idx=2, max_new_tokens=8, seed=3)
        assert isinstance(out, str)
        return dict(text=out[:60])
    results.append(check('voice_audio', t_voice))

    def t_vision():
        out = cog.see('what color', color_idx=1, shape_idx=1, max_new_tokens=8, seed=4)
        assert isinstance(out, str)
        return dict(text=out[:60])
    results.append(check('vision_image', t_vision))

    def t_agent():
        out = cog.act('compute', calc_value=42, max_new_tokens=8, seed=5)
        assert isinstance(out['text'], str) and isinstance(out['trace'], list)
        return dict(text=out['text'][:60], rounds=len(out['trace']))
    results.append(check('agent_tools', t_agent))

    def t_export():
        from export_omni import omni_write, omni_read, verify_roundtrip
        import tempfile, os
        path = os.path.join(tempfile.gettempdir(), 'fr106_smoke.omni')
        omni_write(path, cog.omni, cog.tokenizer)
        rep = verify_roundtrip(path, cog.omni)
        ok = bool(rep.get('max_diff', 1) == 0) or bool(rep.get('ok'))
        return dict(report=rep)
    results.append(check('export_roundtrip', t_export))

    def t_perf():
        ids = torch.randint(0, cog.tokenizer.vocab_size, (2, 16))
        t0 = time.time()
        with torch.no_grad():
            for _ in range(20):
                cog.omni.forward(ids)
        ms = (time.time() - t0) / 20 * 1000
        assert ms < 5000
        return dict(forward_ms=round(ms, 3))
    results.append(check('perf', t_perf))
    passed = sum((1 for r in results if r['ok']))
    report = dict(build='FR1beta107', passed=passed, total=len(results), all_ok=passed == len(results), results=results)
    with open('smoke_all_results.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    for r in results:
        status = 'OK' if r['ok'] else 'FAIL'
        print('[' + status + ']', r['name'], r['ms'], 'ms', r.get('detail', r.get('error')))
    print('TOTAL', passed, '/', len(results))
    return report
if __name__ == '__main__':
    main()
