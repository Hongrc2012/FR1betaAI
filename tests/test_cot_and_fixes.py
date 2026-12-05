import os
import sys
import pytest
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import fr1_basecore
from fr1_omni import OmniLLM, omni_blueprint
from fr1_omni_tokenizer import BOS_ID, IMG_ID, AUD_ID, THINK_ID, EOS_ID
from omni_data import make_tokenizer
from omni_cot_data import CoTDataset, collate, build_chain_text

def test_no_external_sys_path_leak():
    src = open(os.path.join(ROOT, 'fr1_basecore.py'), encoding='utf-8').read()
    assert '/workspace' not in src
    assert '"FR1"' not in src
    assert '_FR1' not in src

def test_cot_dataset_structure():
    tok = make_tokenizer(seed=0)
    ds = CoTDataset(tok, n=12, seed=0)
    s = ds[0]
    assert s['ids'][0] == BOS_ID
    assert THINK_ID in s['ids']
    assert s['ids'][-1] == EOS_ID
    assert s['labels'][0] == -100 and s['labels'][1] == -100
    assert (torch.tensor(s['labels']) != -100).any()
    assert s['target'] in ('red', 'green', 'blue', 'yellow', 'purple', 'low', 'mid', 'high')

def test_cot_collate_shapes():
    tok = make_tokenizer(seed=0)
    ds = CoTDataset(tok, n=9, seed=0)
    batch = collate([ds[i] for i in range(9)])
    assert batch['ids'].shape[0] == 9
    assert batch['labels'].shape == batch['ids'].shape
    assert batch['image'].shape[0] == 9
    assert batch['audio'].shape[0] == 9

def test_chain_text_has_answer():
    c = build_chain_text('image', shape='circle', color='red')
    assert 'red' in c and 'answer' in c
    t = build_chain_text('tone', tone='high')
    assert 'high' in t and 'answer' in t

def test_omni_single_sample_dim_normalization():
    cfg = omni_blueprint('P0_micro', vocab_size=64)
    tok = make_tokenizer(seed=0)
    m = OmniLLM(cfg, tokenizer=tok).eval()
    ids = torch.tensor([[BOS_ID, IMG_ID] + [4, 5]])
    image = torch.rand(3, cfg['img_size'], cfg['img_size'])
    out = m.forward(ids, image=image)
    assert out['logits'].shape[0] == 1
    assert torch.isfinite(out['logits']).all()

def test_cot_trained_model_chain():
    path = os.path.join(ROOT, 'omni_cot.pt')
    if not os.path.exists(path):
        pytest.skip('CoT checkpoint not present')
    from fr1_omni import OmniLLM
    from fr1_omni_tokenizer import OmniTokenizer
    from omni_cot_data import CoTDataset
    blob = torch.load(path, map_location='cpu', weights_only=False)
    cfg = blob['info']['cfg']
    tok = OmniTokenizer.load(blob['tokenizer'])
    m = OmniLLM(cfg, tokenizer=tok).eval()
    m.load_state_dict(blob['state'])
    ds = CoTDataset(tok, n=12, seed=7)
    item = ds[0]
    image = item['image']
    if image is not None and image.dim() == 3:
        image = image[None]
    out = m.forward(torch.tensor([item['ids']]), image=image)
    assert torch.isfinite(out['logits']).all()
    ev = blob['info'].get('cot_eval', {})
    assert ev.get('think_prefix') == 1.0
    assert ev.get('answer_acc') == 1.0
