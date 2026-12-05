import os
import torch
from fr1_basecore import Beta1LMV101
from fr1_blueprint import tau_schedule_for
from fr1_chaos import R_EDGE
from fr1_spec import SEED
BASE_BUILD = 'FR1beta107-base'

def default_config(**overrides):
    n = int(overrides.get('n_layers', 4))
    cfg = dict(vocab_size=120, d_belief=256, embed_rank=256, max_pos=64, chaos_rank=128, n_layers=n, tau_schedule=tau_schedule_for(n), inter_rank=64, stream_rank=64, n_streams=4, n_task=3, cml_rank=64, cml_gain=0.1, dialog_steps=2, style_dim=8, pad_id=0, bos_id=2, eos_id=3, lam_gain=0.15, r_base=R_EDGE)
    cfg.update(overrides)
    return cfg

class BaseModel(Beta1LMV101):

    def perplexity(self, ids, ordered=False, label_smoothing=0.0):
        loss = self.loss_on(ids, ordered=ordered, label_smoothing=label_smoothing)
        return torch.exp(loss)

    def save_checkpoint(self, path, meta=None):
        info = dict(cfg=self.config(), build=BASE_BUILD, param_count=self.param_count())
        if meta:
            info.update(meta)
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(dict(info=info, state=self.state_dict()), path)
        return path

def build(cfg=None, seed=SEED, device='cpu', **overrides):
    config = dict(cfg) if cfg is not None else default_config()
    config.update(overrides)
    torch.manual_seed(int(seed))
    model = BaseModel.from_config(config).to(device)
    return (model, config)

def load_checkpoint(path, map_location='cpu', device=None):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    info = payload.get('info', {})
    cfg = dict(info.get('cfg', default_config()))
    model = BaseModel.from_config(cfg, state=payload['state'])
    if device is not None:
        model = model.to(device)
    return (model, info)

def make_optimizer(model, lr=0.001, weight_decay=0.0):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

def train_step(model, ids, optimizer, ordered=False, label_smoothing=0.0, grad_clip=1.0, scheduler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss_on(ids, ordered=ordered, label_smoothing=label_smoothing)
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    grad_norm = 0.0
    if grad_clip and grad_clip > 0:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    detached = loss.detach()
    return dict(loss=float(detached), ppl=float(torch.exp(detached)), grad_norm=grad_norm)

@torch.no_grad()
def evaluate(model, ids, ordered=False):
    model.eval()
    loss = model.loss_on(ids, ordered=ordered)
    return dict(loss=float(loss), ppl=float(torch.exp(loss)), acc=model.teacher_acc(ids, ordered=ordered))
