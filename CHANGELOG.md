# Changelog

All notable changes and bug fixes to `sciml-nexus` are documented in this file.

## [0.1.0] - 2026-12-05
- Initial release of `sciml-nexus` with 7 architecture backbones, 14 equation templates (`T1`–`T14`), 120 declarative physics models across 8 domains, Typer CLI, FastAPI server, and Gate 1–3 verification suites (`155/155` tests passing).
- Fixed Gate 2 discoveries without altering governing equations:
  - `031` (`cantilever_euler_bernoulli`): ensured `PINNMLP` applies `bc_loss` for free-end Neumann conditions alongside `hard_bc`.
  - `050` (`schrodinger_harmonic_oscillator`): added $\psi(0)=1$ normalization anchor in `bc_loss`.
  - `PINNMLP`: tuned default `RandomFourierFeatures` scale (`sigma=0.35`, `num_features=16`) to avoid 2nd-order derivative conditioning blow-up.
