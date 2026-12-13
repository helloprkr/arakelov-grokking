# Projective Arakelov Height in Grokking (Lane D)

Verifiable, deterministic `float64` research codebase testing whether grokking and Local Learning Coefficient (LLC) dynamics are governed by the joint projective Arakelov height $h_{\mathrm{Ar}}(W)$ across Archimedean ($\|W\|_F$) and 2-adic ($\|W\|_2 \le 2^k$) places, with Softmax Collapse removed via Barron et al. (2026, `arXiv:2610.31642v3`).

## Quick Start

```bash
uv sync
uv run pytest tests/ -v
```

See `GEMINI.md` for project rules and exact mathematical specifications, and `HYPOTHESES.md` for preregistered hypotheses and falsification criteria.
