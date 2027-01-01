# Changelog

## Unreleased

- `AcadosChargingController` works with acados after v0.5.5, where options for code
  generation have moved.
- Comparison with the original toolbox in MATLAB: voltages agree within 9 uV.
- Manual and textbook as PDF, with LaTeX sources and the scripts behind all figures.

## 0.1.0

First public release.

- P2D model of LIONSIMBA in CasADi: x-resolved or lumped heat, three particle models, SEI
  growth and series packs.
- Current, power and voltage control, piecewise profiles and feedback laws.
- LIONSIMBA cell as the PyBaMM parameter set `Torchio2016`, and PyBaMM parameter sets in
  the LIONSIMBA model.
- Reduced model, extended Kalman filter and nonlinear MPC with IPOPT or acados for fast
  charging, and export of C code.
- Eleven examples, as scripts and as notebooks.
