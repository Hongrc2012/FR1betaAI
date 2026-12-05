import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from fr1_chaos import GatedChaoticCell, CoupledMapLattice, DynamicsFiLM, R_EDGE, knowledge_boundary_signal, agent_trigger
from fr1_chaos_core import StackedChaoticCore, DEFAULT_TAU_SCHEDULE
from fr1_belief import TieredMemory
MODALITIES = ('text', 'image', 'audio')
MOD_ID = {m: i for i, m in enumerate(MODALITIES)}
DECISIONS = ('clear', 'unclear', 'missing_kb')
TOOLS = ('rag_search', 'web_search', 'calculator', 'ask_user', 'memory_write')
STYLE_NAMES = ('quality', 'coherence', 'softness', 'tactfulness', 'rigor', 'humor', 'formality', 'verbosity')
DEFAULT_STYLE = (1.0, 1.0, 0.9, 0.9, 0.5, 0.0, 0.5, 0.5)
TONE_IDX = (2, 3, 4)
BUILD = 'FR1beta107-mm'

def mm_config(scale=1, vocab_size=256, d=128, chaos_rank=48, n_layers=2, inter_rank=32, img_dim=64, aud_dim=64, n_streams=4, stream_rank=32, cml_rank=24, cml_gain=0.1, dialog_steps=1, max_seq=16, n_reason_steps=2, fast_steps=1, max_loops=4, mem_slots=12, mem_tiers=3, n_key=6, entity_dim=6, half_life=8, style_dim=8, kout=8, d_h2=32, relay_out=3, tau=None, r_base=R_EDGE, chaos_w=0.25):
    if tau is None:
        tau = [DEFAULT_TAU_SCHEDULE[i % len(DEFAULT_TAU_SCHEDULE)] for i in range(int(n_layers))]
    return dict(build=BUILD, scale=int(scale), vocab_size=int(vocab_size), d=int(d), chaos_rank=int(chaos_rank), n_layers=int(n_layers), inter_rank=int(inter_rank), tau_schedule=[float(x) for x in tau], img_dim=int(img_dim), aud_dim=int(aud_dim), n_streams=int(n_streams), stream_rank=int(stream_rank), cml_rank=int(cml_rank), cml_gain=float(cml_gain), dialog_steps=int(dialog_steps), max_seq=int(max_seq), n_reason_steps=int(n_reason_steps), fast_steps=int(fast_steps), max_loops=int(max_loops), mem_slots=int(mem_slots), mem_tiers=int(mem_tiers), n_key=int(n_key), entity_dim=int(entity_dim), half_life=int(half_life), style_dim=int(style_dim), kout=int(kout), d_h2=int(d_h2), relay_out=int(relay_out), r_base=float(r_base), chaos_w=float(chaos_w))

class ModalityProjector(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.tok = nn.Embedding(cfg['vocab_size'], d)
        self.img = nn.Linear(cfg['img_dim'], d, bias=False) if cfg['img_dim'] > 0 else None
        self.aud = nn.Linear(cfg['aud_dim'], d, bias=False) if cfg['aud_dim'] > 0 else None
        self.type_emb = nn.Embedding(len(MODALITIES), d)
        self.norm = nn.LayerNorm(d)

    def forward(self, text=None, image=None, audio=None):
        parts = []
        types = []
        if text is not None:
            parts.append(self.tok(text))
            types.append(torch.full((text.shape[0], text.shape[1]), MOD_ID['text'], device=text.device, dtype=torch.long))
        if image is not None and self.img is not None:
            parts.append(self.img(image))
            types.append(torch.full((image.shape[0], image.shape[1]), MOD_ID['image'], device=image.device, dtype=torch.long))
        if audio is not None and self.aud is not None:
            parts.append(self.aud(audio))
            types.append(torch.full((audio.shape[0], audio.shape[1]), MOD_ID['audio'], device=audio.device, dtype=torch.long))
        if not parts:
            raise ValueError('empty multimodal input')
        x = torch.cat(parts, dim=1)
        t = torch.cat(types, dim=1)
        return (self.norm(x + self.type_emb(t)), t)

    def text_features(self, text):
        return self.tok(text)

class MeaningEncoder(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.core = StackedChaoticCore(d, d, rank=cfg['chaos_rank'], n_layers=cfg['n_layers'], tau_schedule=cfg['tau_schedule'], inter_rank=cfg['inter_rank'], r_base=cfg['r_base'])
        self.proj = nn.Linear(d, d)
        self.h_dim = d

    def forward(self, x, film=None, ordered=False):
        B, T, _ = x.shape
        h = torch.zeros(B, self.h_dim, device=x.device, dtype=x.dtype)
        states = []
        lyaps = []
        for i in range(T):
            out = self.core.step(h, x[:, i], film=film, return_lyap=True, ordered=ordered)
            h = out['belief']
            states.append(h)
            lyaps.append(out['lambdas'])
        states = torch.stack(states, dim=1)
        mean = self.proj(states.mean(dim=1))
        return (mean, states, lyaps)

class QueryAttention(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.d = d

    def forward(self, query_vec, states):
        q = self.q(query_vec)
        k = self.k(states)
        v = self.v(states)
        scores = torch.einsum('bd,btd->bt', q, k) / math.sqrt(self.d)
        weight = F.softmax(scores, dim=-1)
        pooled = torch.einsum('bt,btd->bd', weight, v)
        return (pooled, weight)

class ReasoningCell(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.cell = GatedChaoticCell(d, 2 * d, rank=cfg['chaos_rank'], r_base=cfg['r_base'], chaos_w=cfg['chaos_w'], learn_r=True)
        self.cml = CoupledMapLattice(d, 2 * d, rank=cfg['cml_rank'])
        self.d = d
        self.dialog_steps = cfg['dialog_steps']
        self.cml_gain = cfg['cml_gain']

    def step(self, belief, ctx, film, ordered=False):
        context = ctx
        if self.dialog_steps > 0:
            h = self.cml.to_state(belief)
            for _ in range(self.dialog_steps):
                h, _, _, _ = self.cml.step(h, context, film[2])
            belief = belief + self.cml_gain * (h - 0.5)
        out = self.cell.step(belief, context, film=film, return_lyap=True, ordered=ordered)
        return out

class ForgetMemory(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.slots = cfg['mem_slots']
        self.d = d
        cap = max(1, cfg['mem_slots'] // max(1, cfg['mem_tiers']))
        hi = max(1, cfg['half_life'])
        tiers = tuple(((cap, hi * 2 ** i) for i in range(int(cfg['mem_tiers']))))
        self.mem = TieredMemory(d, tiers=tiers)

    def init_state(self, B, device, dtype):
        mem, strength, pointers = self.mem.init_state(B, device, dtype)
        return (mem, strength, pointers)

    def read(self, query, state):
        mem, strength, pointers = state
        return self.mem.read(query, mem, strength)

    def write(self, belief, state, lyap=None):
        mem, strength, pointers = state
        return self.mem.write(belief, mem, strength, pointers, lyap=lyap)

class KeyCompressor(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.queries = nn.Parameter(torch.randn(cfg['n_key'], d) * 0.1)
        self.out = nn.Linear(d, d, bias=False)
        self.d = d

    def forward(self, trace):
        t = torch.stack(trace, dim=1) if isinstance(trace, (list, tuple)) else trace
        scores = torch.einsum('kd,btd->bkt', self.queries, t) / math.sqrt(self.d)
        weight = F.softmax(scores, dim=-1)
        keys = torch.einsum('bkt,btd->bkd', weight, t)
        return (self.out(keys), weight)

class KnowledgeProbe(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.query = nn.Linear(d, d, bias=False)
        self.suff = nn.Sequential(nn.Linear(d + 4, max(8, d // 2)), nn.SiLU(), nn.Linear(max(8, d // 2), 1))
        self.d = d

    def forward(self, belief, mem_state, states=None, query_vec=None):
        mem, strength, _ = mem_state
        q = self.query(belief)
        scores = torch.einsum('bsd,bd->bs', mem, q) / math.sqrt(self.d)
        weight = F.softmax(scores + torch.log(strength.clamp_min(0.0001)), -1)
        retrieved = torch.einsum('bs,bsd->bd', weight, mem)
        feats = [belief, scores.max(dim=-1).values.unsqueeze(-1), scores.mean(dim=-1, keepdim=True)]
        if states is not None and query_vec is not None:
            tok = torch.einsum('bd,btd->bt', query_vec, states) / math.sqrt(self.d)
            feats.append(tok.max(dim=-1, keepdim=True).values)
            feats.append(tok.mean(dim=-1, keepdim=True))
        else:
            z = scores.new_zeros(scores.shape[0], 1)
            feats.extend([z, z])
        suff = torch.sigmoid(self.suff(torch.cat(feats, dim=-1))).squeeze(-1)
        return (retrieved, suff)

class RelayGate(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.net = nn.Sequential(nn.Linear(d + d + 1, d), nn.SiLU(), nn.Linear(d, cfg['relay_out']))

    def forward(self, belief, keys, sufficiency):
        k = keys.mean(dim=1)
        return self.net(torch.cat([belief, k, sufficiency.unsqueeze(-1)], dim=-1))

class PromptAnalyzer(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        ds = cfg['style_dim']
        self.think = DynamicsFiLM(ds, d)
        self.answer = DynamicsFiLM(ds, d)
        self.to_query = nn.Linear(ds, d)
        self.from_content = nn.Linear(d, d, bias=False)
        self.from_entity = nn.Linear(cfg['entity_dim'], d, bias=False)
        self.register_buffer('default_style', torch.tensor(DEFAULT_STYLE[:ds], dtype=torch.float32))

    def resolve(self, style, B, device, dtype):
        if style is None:
            return self.default_style.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
        s = torch.as_tensor(style, dtype=dtype, device=device)
        if s.dim() == 1:
            s = s.unsqueeze(0).expand(B, -1)
        return s

    def forward(self, style=None, query=None, entity=None, B=1, device=None, dtype=None):
        s = self.resolve(style, B, device, dtype)
        if entity is not None:
            q = self.from_entity(entity)
            if query is not None:
                q = q + 0.3 * self.from_content(query)
        else:
            q = self.to_query(s)
            if query is not None:
                q = q + self.from_content(query)
        query_vec = torch.tanh(q)
        return (s, self.think(s), self.answer(s), query_vec)

class AgentCaller(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        self.tool = nn.Linear(d, len(TOOLS), bias=True)
        self.query = nn.Linear(d, d, bias=True)

    def forward(self, belief):
        return (self.tool(belief), self.query(belief))

class AnalogyHead(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d = cfg['d']
        r = max(8, d // 4)
        self.rel_dim = r
        self.rel = nn.Linear(d, r, bias=False)

    def forward(self, belief, mem_state):
        mem, strength, _ = mem_state
        rq = self.rel(belief)
        rs = self.rel(mem)
        scores = torch.einsum('br,bsr->bs', rq, rs) / math.sqrt(self.rel_dim)
        weight = F.softmax(scores + torch.log(strength.clamp_min(0.0001)), -1)
        analog = torch.einsum('bs,bsd->bd', weight, mem)
        return (analog, weight)

class MMRegistry:

    def __init__(self):
        self.modalities = {}
        self.knowledge = {}
        self.tools = {}
        self.strategies = {}

    def register_modality(self, name, fn):
        self.modalities[name] = fn
        return self

    def register_knowledge(self, name, fn):
        self.knowledge[name] = fn
        return self

    def register_tool(self, name, fn):
        self.tools[name] = fn
        return self

    def register_strategy(self, name, fn):
        self.strategies[name] = fn
        return self

class MultimodalReasoner(nn.Module):
    DECISIONS = DECISIONS
    MODES = ('fast', 'deep')

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg['d']
        self.projector = ModalityProjector(cfg)
        self.prompter = PromptAnalyzer(cfg)
        self.encoder = MeaningEncoder(cfg)
        self.qattn = QueryAttention(cfg['d'])
        self.belief_init = nn.Linear(2 * d, d)
        self.reason_cell = ReasoningCell(cfg)
        self.memory = ForgetMemory(cfg)
        self.compressor = KeyCompressor(cfg)
        self.kprobe = KnowledgeProbe(cfg)
        self.gate = RelayGate(cfg)
        self.agent = AgentCaller(cfg)
        self.analogy = AnalogyHead(cfg)
        self.answer_in = nn.Linear(2 * d, d)
        self.answer_head = nn.Linear(d, cfg['kout'])
        self.understand_head = nn.Linear(d, cfg['d_h2'])
        self.relay_head = nn.Linear(d, cfg['relay_out'])
        self.tone_head = nn.Linear(d, 3)
        self.entity_head = nn.Linear(d, cfg['entity_dim'])
        self._registry = None

    @property
    def registry(self):
        if self._registry is None:
            self._registry = MMRegistry()
        return self._registry

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

    def _context(self, belief, mem_state, trace):
        read, _ = self.memory.read(belief, mem_state)
        keys, _ = self.compressor(trace + [belief]) if trace else self.compressor([belief])
        return torch.cat([read, keys.mean(dim=1)], dim=-1)

    def _steps(self, belief, mem_state, film, n_steps, ordered=False):
        trace = []
        mean_lyap = None
        for _ in range(int(n_steps)):
            ctx = self._context(belief, mem_state, trace)
            out = self.reason_cell.step(belief, ctx, film, ordered=ordered)
            belief = out[0]
            mean_lyap = out[1].mean()
            mem_state = self.memory.write(belief, mem_state, out[1])
            trace.append(belief)
        return (belief, mem_state, trace, mean_lyap)

    def _prepare(self, text, image, audio, style, entity, ordered):
        x, _ = self.projector(text=text, image=image, audio=audio)
        B = x.shape[0]
        device, dtype = (x.device, x.dtype)
        query = self.projector.text_features(text).mean(dim=1) if text is not None else None
        if entity is not None:
            entity = torch.as_tensor(entity, dtype=dtype, device=device)
            if entity.dim() == 1:
                entity = entity.unsqueeze(0)
        s, film_t, film_a, query_vec = self.prompter(style, query=query, entity=entity, B=B, device=device, dtype=dtype)
        mean, states, _ = self.encoder(x, film=film_t, ordered=ordered)
        att, att_w = self.qattn(query_vec, x)
        belief = self.belief_init(torch.cat([mean, att], dim=-1))
        mem_state = self.memory.init_state(B, device, dtype)
        return dict(x=x, style=s, film_t=film_t, film_a=film_a, query_vec=query_vec, states=states, mean=mean, att=att, att_w=att_w, belief=belief, mem_state=mem_state)

    def _readout(self, belief, mem_state, retrieved, suff, film_a, query_vec, att):
        styled = film_a[0] * belief + film_a[1]
        ans_belief = torch.cat([styled + retrieved, att], dim=-1)
        ans_belief = self.answer_in(ans_belief)
        analog, analog_w = self.analogy(belief, mem_state)
        return dict(answer=self.answer_head(ans_belief), understand=self.understand_head(belief + retrieved), relay=self.relay_head(belief), tone=torch.sigmoid(self.tone_head(styled)), entity=self.entity_head(belief + query_vec), retrieved=retrieved, sufficiency=suff, analog=analog, analog_w=analog_w)

    def forward(self, text=None, image=None, audio=None, style=None, entity=None, ordered=False):
        p = self._prepare(text, image, audio, style, entity, ordered)
        belief, mem_state, trace, mean_lyap = self._steps(p['belief'], p['mem_state'], p['film_t'], self.cfg['n_reason_steps'], ordered)
        retrieved, suff = self.kprobe(belief + p['query_vec'], mem_state, states=p['states'], query_vec=p['query_vec'])
        keys, _ = self.compressor(trace)
        gate_logits = self.gate(belief, keys, suff)
        out = self._readout(belief, mem_state, retrieved, suff, p['film_a'], p['query_vec'], p['att'])
        styled = p['film_a'][0] * belief + p['film_a'][1]
        agent_tool, agent_query = self.agent(styled)
        out.update(style=p['style'], belief=belief, gate=gate_logits, mean_lyap=mean_lyap, att_w=p['att_w'], agent_tool=agent_tool, agent_query=agent_query, memory=mem_state[0], strength=mem_state[1], trace=trace)
        return out

    @torch.no_grad()
    def reason(self, text=None, image=None, audio=None, style=None, entity=None, mode='deep', ordered=False):
        if mode not in self.MODES:
            raise ValueError('mode must be fast or deep')
        p = self._prepare(text, image, audio, style, entity, ordered)
        mem_state = p['mem_state']
        belief = p['belief']
        if mode == 'fast':
            belief, mem_state, trace, mean_lyap = self._steps(belief, mem_state, p['film_t'], self.cfg['fast_steps'], ordered)
            retrieved, suff = self.kprobe(belief + p['query_vec'], mem_state, states=p['states'], query_vec=p['query_vec'])
            out = self._readout(belief, mem_state, retrieved, suff, p['film_a'], p['query_vec'], p['att'])
            out.update(mode='fast', n_loops=0, loops=[], final_decision='fast', agent_call=None, sufficiency=suff)
            return out
        loops = []
        trace = []
        retrieved, suff = (None, None)
        decision = 0
        agent_call = None
        base = p['belief']
        for loop in range(self.cfg['max_loops']):
            belief, mem_state, trace, mean_lyap = self._steps(belief, mem_state, p['film_t'], self.cfg['n_reason_steps'], ordered)
            retrieved, suff = self.kprobe(belief + p['query_vec'], mem_state, states=p['states'], query_vec=p['query_vec'])
            keys, _ = self.compressor(trace)
            g = self.gate(belief, keys, suff)
            decision = int(g.argmax(dim=-1).flatten()[0].item())
            kb = knowledge_boundary_signal(suff)
            fire, why, score = agent_trigger(suff, mean_lyap, kb)
            loops.append(dict(loop=loop, decision=DECISIONS[decision], sufficiency=round(float(suff.flatten()[0]), 6), boundary=round(float(kb.flatten()[0]), 6), reason=why, trigger_score=round(score, 6)))
            if decision == 0:
                break
            if decision == 1:
                belief = belief + 0.1 * torch.tanh(base)
                continue
            tool_logits, agent_query = self.agent(p['film_a'][0] * belief + p['film_a'][1])
            tool_id = int(tool_logits.argmax(dim=-1).flatten()[0].item())
            agent_call = dict(tool=TOOLS[tool_id], trigger=bool(fire or decision == 2), boundary=why, gate=DECISIONS[decision], query=agent_query.flatten()[0].tolist())
            break
        out = self._readout(belief, mem_state, retrieved, suff, p['film_a'], p['query_vec'], p['att'])
        out.update(mode='deep', n_loops=len(loops), loops=loops, final_decision=DECISIONS[decision], agent_call=agent_call, sufficiency=suff)
        return out

    def config(self):
        return dict(self.cfg)

    @classmethod
    def from_config(cls, cfg, state=None):
        model = cls(dict(cfg))
        if state is not None:
            model.load_state_dict(state)
        return model

    def save_checkpoint(self, path, meta=None):
        info = dict(cfg=self.config(), build=BUILD, param_count=self.param_count())
        if meta:
            info.update(meta)
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(dict(info=info, state=self.state_dict()), path)
        return path

    @classmethod
    def load_checkpoint(cls, path, map_location='cpu'):
        payload = torch.load(path, map_location=map_location, weights_only=False)
        return (cls.from_config(payload['info']['cfg'], state=payload['state']), payload['info'])

    def gguf_items(self):
        return [(k, v.detach().cpu().numpy().astype('float32')) for k, v in self.state_dict().items()]

def build(seed=0, device='cpu', **overrides):
    cfg = mm_config(**overrides)
    torch.manual_seed(int(seed))
    model = MultimodalReasoner(cfg).to(device)
    return (model, cfg)
