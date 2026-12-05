import torch
from fr1_association import AssociativeMemory, ConceptGraph, LowRankAssociator, train_associator, resolve
from fr1_imagination import ImaginationEngine, train_gate, rectangle_concept
from fr1_omni import OmniLLM, decode_answer
from fr1_omni_tokenizer import IMG_ID, AUD_ID, THINK_ID
from omni_data import make_tokenizer, render_image, render_tone
BUILD = 'FR1beta107-cognition'
PERSONAS = {'teacher': 'you are a patient teacher who explains step by step', 'poet': 'you are a creative poet who writes vivid images', 'doctor': 'you are a careful doctor who asks about symptoms', 'engineer': 'you are a precise engineer who reasons about structure'}

class Cognition:

    def __init__(self, omni=None, tokenizer=None, seed=0, with_learned=True):
        self.seed = int(seed)
        self.tokenizer = tokenizer if tokenizer is not None else make_tokenizer(seed=seed)
        self.omni = omni
        graph = ConceptGraph()
        learned = None
        if with_learned:
            learned = train_associator(steps=300, seed=seed)['model']
        self.memory = AssociativeMemory(graph, learned)
        self.imagination = ImaginationEngine(train_gate(seed=seed)['gate'])
        self.persona = None

    def set_persona(self, name):
        if name not in PERSONAS:
            raise KeyError(name)
        self.persona = name
        return PERSONAS[name]

    def associate(self, word, top_k=6):
        return self.memory.associate(word, top_k=top_k)

    def imagine(self, seed=None, boldness=0.6):
        return self.imagination.imagine(seed=seed, boldness=boldness)

    def imagine_report(self):
        return self.imagination.chain_report(boldness=0.6)

    @torch.no_grad()
    def reason(self, text, max_new_tokens=24, seed=0):
        if self.omni is None:
            return ''
        tok = self.tokenizer
        ids = [tok.id_of('<bos>')] + tok.encode(text)
        out = self.omni.generate(ids, max_new_tokens=max_new_tokens, seed=seed)
        return decode_answer(tok, out)

    @torch.no_grad()
    def chat(self, message, persona=None, max_new_tokens=24, seed=0):
        if self.omni is None:
            return ''
        p = persona or self.persona
        sys = PERSONAS.get(p, 'you are a helpful assistant')
        msgs = [('system', sys), ('user', message)]
        ids = self.tokenizer.chat_template(msgs)
        out = self.omni.generate(ids, max_new_tokens=max_new_tokens, seed=seed)
        return decode_answer(self.tokenizer, out)

    @torch.no_grad()
    def roleplay(self, persona, turns, max_new_tokens=20, seed=0):
        self.set_persona(persona)
        replies = []
        history = [('system', PERSONAS[persona])]
        for user_msg in turns:
            history.append(('user', user_msg))
            ids = self.tokenizer.chat_template(history)
            out = self.omni.generate(ids, max_new_tokens=max_new_tokens, seed=seed)
            reply = decode_answer(self.tokenizer, out)
            replies.append(reply)
            history.append(('assistant', reply))
        return dict(persona=persona, replies=replies)

    @torch.no_grad()
    def see(self, text, color_idx=0, shape_idx=0, seed=0, max_new_tokens=20):
        if self.omni is None:
            return ''
        cfg = self.omni.cfg
        image = render_image(color_idx, shape_idx, cfg['img_size'], seed=seed)[None]
        tok = self.tokenizer
        ids = tok.chat_template([('system', ''), ('user', [IMG_ID] + tok.encode(text))])
        out = self.omni.generate(ids, image=image, max_new_tokens=max_new_tokens, seed=seed)
        return decode_answer(tok, out)

    @torch.no_grad()
    def listen(self, text, tone_idx=2, seed=0, max_new_tokens=20):
        if self.omni is None:
            return ''
        cfg = self.omni.cfg
        audio = render_tone(tone_idx, cfg['aud_len'], seed=seed)[None]
        tok = self.tokenizer
        ids = tok.chat_template([('system', ''), ('user', [AUD_ID] + tok.encode(text))])
        out = self.omni.generate(ids, audio=audio, max_new_tokens=max_new_tokens, seed=seed)
        return decode_answer(tok, out)

    @torch.no_grad()
    def act(self, prompt, tools=None, calc_value=None, max_new_tokens=16, seed=0):
        if self.omni is None:
            return dict(text='', trace=[])
        if calc_value is not None:
            self.omni.tools.register('calc', lambda: calc_value)
        if tools:
            for name, fn in tools.items():
                self.omni.tools.register(name, fn)
        tok = self.tokenizer
        ids = tok.chat_template([('system', ''), ('user', prompt)])
        res = self.omni.generate_with_tools(ids, max_new_tokens=max_new_tokens, seed=seed)
        return dict(text=res['text'], trace=res['trace'])

def load_cognition(ckpt='omni_cot.pt', seed=0, with_learned=True):
    tok = make_tokenizer(seed=seed)
    omni, _ = OmniLLM.load_checkpoint(ckpt, map_location='cpu')
    omni.tokenizer = tok
    return Cognition(omni=omni, tokenizer=tok, seed=seed, with_learned=with_learned)

def build_cognition(seed=0, with_omni=True, with_learned=True, **model_kw):
    from fr1_omni import build
    tok = make_tokenizer(seed=seed)
    omni = None
    if with_omni:
        omni = build(seed=seed, device='cpu', tokenizer=tok, vocab_size=tok.vocab_size, **model_kw)[0]
    return Cognition(omni=omni, tokenizer=tok, seed=seed, with_learned=with_learned)
