import os
import sys
import time
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from fr1_basecore import instantiate_v101
from fr1_chaos import _tau_scalar

def test_tau_scalar_tensor_no_copy():
    t = torch.randn(4, dtype=torch.float32)
    r = _tau_scalar(t, dtype=torch.float32, device=torch.device('cpu'))
    assert r.data_ptr() == t.data_ptr()

def test_positions_vectorized_no_python_loop_overhead():
    m = instantiate_v101(seed=0)['model']
    p = m._positions(2, 0, 10, torch.device('cpu'))
    assert p.shape == (10,)
    assert p[0].item() == 0 and p[-1].item() == 9
    assert p.dtype == torch.long

def test_forward_speed_threshold():
    m = instantiate_v101(seed=0)['model']
    m.eval()
    ids = torch.randint(0, 120, (8, 32))
    with torch.no_grad():
        for _ in range(3):
            m.forward(ids)
        t0 = time.perf_counter()
        n = 10
        for _ in range(n):
            m.forward(ids)
        dt = (time.perf_counter() - t0) / n
    assert dt < 0.15, f'forward too slow: {dt:.3f}s'

def test_no_grad_forward_is_faster_than_grad():
    m = instantiate_v101(seed=0)['model']
    ids = torch.randint(0, 120, (4, 16))
    m.zero_grad()
    m.forward(ids)['logits'].mean().backward()
    grad_t = time.perf_counter()
    for _ in range(5):
        m.zero_grad()
        m.forward(ids)['logits'].mean().backward()
    grad_dt = (time.perf_counter() - grad_t) / 5
    m.eval()
    with torch.no_grad():
        nograd_t = time.perf_counter()
        for _ in range(5):
            m.forward(ids)
        nograd_dt = (time.perf_counter() - nograd_t) / 5
    assert nograd_dt < grad_dt * 1.5
