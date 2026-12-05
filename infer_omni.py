import argparse
from fr1_omni import OmniLLM
from fr1_omni_tokenizer import IMG_ID, AUD_ID
from omni_data import render_image, render_tone

def load(path='omni_trained.pt', device='cpu'):
    model, info = OmniLLM.load_checkpoint(path, map_location=device)
    return (model, info)

def build_messages(model, text, kind=None):
    if kind == 'image':
        content = [IMG_ID] + model.tokenizer.encode(text)
    elif kind == 'audio':
        content = [AUD_ID] + model.tokenizer.encode(text)
    else:
        content = model.tokenizer.encode(text)
    return [('system', ''), ('user', content)]

def run(model, text, kind=None, max_new_tokens=24, seed=0, calc_value=None):
    if calc_value is not None:
        model.tools.register('calc', lambda: calc_value)
    tok = model.tokenizer
    msgs = build_messages(model, text, kind)
    ids = tok.chat_template(msgs)
    image = audio = None
    if kind == 'image':
        image = render_image(0, 0, model.cfg['img_size'], seed=seed)[None]
    elif kind == 'audio':
        audio = render_tone(2, model.cfg['aud_len'], seed=seed)[None]
    res = model.generate_with_tools(ids, image=image, audio=audio, max_new_tokens=max_new_tokens, seed=seed)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='omni_trained.pt')
    ap.add_argument('--text', default='what is in the image')
    ap.add_argument('--kind', default='text', choices=['text', 'image', 'audio'])
    ap.add_argument('--max-new', type=int, default=24)
    args = ap.parse_args()
    model, info = load(args.ckpt)
    res = run(model, args.text, args.kind, args.max_new)
    print('text:', res['text'])
    for step in res['trace']:
        print('round', step['round'], 'refuse', step['decide']['refuse'], 'tool', step.get('tool'), 'suff', step['decide']['sufficiency'])
if __name__ == '__main__':
    main()
