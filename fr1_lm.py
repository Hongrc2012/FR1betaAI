import numpy as np
import torch
from fr1_stream_lm import Beta1LM
from fr1_blueprint import BLUEPRINTS, deep_blueprint, analytic_breakdown
GGUF_NS = 'uai_reason.fr1.lm'

class Dev1LM(Beta1LM):

    def gguf_items(self):
        return [(f'{GGUF_NS}.{k}', t.detach().cpu().numpy().astype(np.float32)) for k, t in self.state_dict().items()]

    @classmethod
    def from_blueprint(cls, name='P0_mechanism', state=None):
        bp = deep_blueprint() if name == 'P2_1B_deep' else BLUEPRINTS[name]
        cfg = dict(bp['cfg'])
        m = cls.from_config(cfg)
        if state is not None:
            m.load_state_dict(state)
        return m

    def param_breakdown(self):
        return analytic_breakdown(self.config())

    @property
    def n_blocks(self):
        return self.core.L

def embed_rank_probe(V=32768, ks=(64, 128, 256), B=512, probe_cols=512, seed=0):
    torch.manual_seed(seed)
    rows = []
    for k in ks:
        low = torch.randn(V, k) * 0.02
        h = torch.randn(B, k)
        logits_p = h @ low[:probe_cols].T
        Q, _ = torch.linalg.qr(h)
        resid = logits_p - Q @ (Q.T @ logits_p)
        rel = float(resid.norm() / logits_p.norm())
        rows.append(dict(embed_rank=int(k), vocab_size=V, probe_cols=int(probe_cols), theoretical_max_rank=min(B, int(k), V), subspace_dim=int(k), projection_relative_residual=round(rel, 8), rank_respects_k=bool(rel < 1e-05), expr_density=round(int(k) / V, 6)))
    return dict(rows=rows, all_respect_k=all((r['rank_respects_k'] for r in rows)), verdict='0  rank(logits)  k k=64  32K64    embed_rank 64256k  + GPU', caveat='')

def verify_full_bp(name='P0_mechanism', seq_len=8, batch=2, seed=0):
    torch.manual_seed(seed)
    m = Dev1LM.from_blueprint(name)
    cfg = m.config()
    ids = torch.randint(4, min(cfg['vocab_size'], 256), (batch, seq_len))
    loss = m.loss_on(ids, ordered=True)
    loss.backward()
    ps = list(m.parameters())
    finite = [p for p in ps if p.grad is not None and torch.isfinite(p.grad).all()]
    return dict(blueprint=name, params=m.param_count(), loss=float(loss.detach()), n_param_tensors=len(ps), finite_grad_tensors=len(finite), all_receive_grad=len(finite) == len(ps), n_blocks=m.n_blocks, embed_rank=m.k, vocab_size=m.V, r_raw_trainable=bool(m.core.cells[0].r_raw.requires_grad), verdict='/ 4  / N  / CML /  / r_raw  BP')
