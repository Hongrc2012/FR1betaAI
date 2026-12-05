# FR1 (beta107)

FR1 is a small-scale, research-grade transformer codebase in pure Python + PyTorch:
a scaled base LM ("fr1base") plus a compact multi-modal "omni" model with
chaotic heads (`boundary_head`, `tool_head`) for structured outputs such as
refusal and tool-calling decisions.

## What is in this release

- **Code only.** No trained weights are shipped. The archive is a pipeline
  verification and design blueprint, not a model with validated capabilities.
  Do not interpret benchmarks from small/synthetic runs as quality claims.
- ~75 source modules (`fr1_*.py`), train/eval/export/inference entry points,
  and a `tests/` suite (pytest).

## Architecture notes

- Base tiers (from `fr1_scale.py` / `verify_scaling.py`):
  - P0 ≈ 466K, P1 ≈ 5.4M, P2 ≈ 42.3M parameters (pure-Python estimator verified against the scaling script)
- RoPE + standard multi-head attention; MLP is a **2-matrix SiLU** block (not SwiGLU).
- Weight tying on embeddings; chaos heads attached to the omni model.
- Omni model has toy image/audio tokenizers (`fr1_omni_tokenizer.py`,
  `omni_data.py`) — demonstration-level multi-modality, not production.

## Quick start

```bash
pip install torch numpy sympy pytest
# 1) unit tests
pytest tests/ -q
# 2) train a small omni checkpoint, then run the smoke suite
python train_cot.py          # default output: omni_cot.pt
python smoke_all.py          # writes smoke_all_results.json
# (train_omni.py is the base omni trainer; default output: omni_trained.pt)
```

## Status

`beta107` — development snapshot. Expect breaking changes between betas.

## License

MIT (see `LICENSE`).
