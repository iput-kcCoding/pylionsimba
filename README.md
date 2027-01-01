# pyLIONSIMBA

[![PyPI](https://img.shields.io/pypi/v/pylionsimba)](https://pypi.org/project/pylionsimba/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25823929.svg)](https://doi.org/10.5281/zenodo.25823929)

Python port of [LIONSIMBA](https://github.com/lionsimbatoolbox/LIONSIMBA), the MATLAB
toolbox for P2D (Doyle-Fuller-Newman) simulation of Li-ion cells. Equations are written in
CasADi, parameters are PyBaMM `ParameterValues`, and a reduced model derived from the same
parameters supports state estimation and model predictive control with IPOPT or acados.
The port is independent: it is not maintained or endorsed by the authors of LIONSIMBA.

- **P2D model:** x-resolved or lumped heat, three particle models, SEI growth, series packs
- **Control inputs:** current, power, voltage, piecewise profiles and feedback laws
- **PyBaMM:** `Torchio2016` (the LIONSIMBA cell) is registered as a PyBaMM parameter set,
  and PyBaMM sets such as `Chen2020` run in the LIONSIMBA model
- **Estimation and control:** 14-state reduced model, extended Kalman filter, NMPC for fast
  charging, C code export

> **Signs.** As in LIONSIMBA, a **positive current density charges** the cell and `x` runs
> from the positive to the negative collector. PyBaMM uses the opposite of both.

## Install

```bash
pip install "pylionsimba[plot]"
```

Python 3.11 or later is needed. For development, from a copy of the repository:

```bash
conda env create -f environment.yml   # pinned versions, or: pip install -e ".[dev]"
conda activate pylionsimba
pytest -m "not integration"           # about 20 s, drop the filter for all tests
```

acados is optional. Build it from source, install `acados_template`, and set
`ACADOS_SOURCE_DIR` and `LD_LIBRARY_PATH`. Results here use commit
`48e223e85f0408ebfd1d8c6d6fb0589e9c41b3aa` with CasADi 3.8.1. acados prints a warning that
it is not tested with this CasADi version.

## Use

```python
import pybamm
import pylionsimba

values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.9)
model = pylionsimba.LIONSIMBA(
    {"particle": "Fickian diffusion", "MATLAB quirks": "false"}, values
)
simulation = pylionsimba.Simulation(model)
solution = simulation.solve(3600, current_density=-29.23)  # 1C discharge [A.m-2]
voltage = solution["Voltage [V]"].entries
rest = simulation.solve(600, current_density=0.0, initial_state=solution.last_state)
```

```python
from pylionsimba.control import ChargingController, ExtendedKalmanFilter

model = pylionsimba.ReducedModel("Torchio2016")
estimator = ExtendedKalmanFilter(model, dt=10.0, initial_soc=0.3)
controller = ChargingController(model)  # or AcadosChargingController
estimator.update(voltage=3.80, temperature=298.2, current_density=0.0)
current_density = controller.solve(estimator.x).current_density
```

`"MATLAB quirks": "true"` is the default and reproduces the toolbox, **including five
defects**. One of them makes the irreversible heat more than twice too large. See
[docs/porting_notes.md](https://github.com/iput-kcCoding/pylionsimba/blob/main/docs/porting_notes.md), which also maps MATLAB names to Python.

## Documentation

- [Manual](https://github.com/iput-kcCoding/pylionsimba/blob/main/docs/manual/pylionsimba-manual.pdf):
  installation, options, parameters, results, the examples and all public functions
- [Textbook](https://github.com/iput-kcCoding/pylionsimba/blob/main/docs/textbook/pylionsimba-textbook.pdf),
  *Lithium-Ion Cells with pylionsimba*: derivation of the equations, numerical methods,
  estimation, predictive control and C code, with exercises and solutions

LaTeX sources and scripts are in `docs/manual` and `docs/textbook`.

## Examples

Scripts in `examples/` save figures to `examples/figures/`. Every script has a notebook of
the same name with the same steps, explanations and stored output:

```bash
pip install -e ".[notebook]"   # not needed with environment.yml
jupyter lab examples
```

| Script | LIONSIMBA example |
|---|---|
| `cc_cv_charge.py` | `CC_CV_charge.m` |
| `current_profiles.py` | `CarCycling_example1/2.m`, `custom_current_profile.m`, `continous_custom_current_profile.m` (same kinds of input) |
| `proportional_voltage_control.py` | `Proportional_voltage_control.m`, `..._battery_pack.m` |
| `constant_power_charge.py` | `const_power_charging.m` |
| `c_rates.py` | `different_c_rates.m`, `isothermal_simulations.m` |
| `heat_exchange.py` | `different_heat_exchange.m` |
| `solid_diffusion_schemes.py` | `solidPhaseDiffusionSchemes.m` |
| `series_pack.py` | `multipleCells.m` |
| `sei_ageing.py`, `compare_with_pybamm.py`, `fast_charging_nmpc.py` | new |

`fast_charging_nmpc.py` takes about three minutes with IPOPT. With `--controller "acados
rti"` it takes about 25 s, most of it compilation.

## Validation

Tables come from `validation/run_validation.py` and are stored in `validation/results/`.

| Check | Result |
|---|---|
| Residuals against the unmodified `batteryModel.m`, run in GNU Octave 8.4 | 15 of 15 configurations agree within 1e-9 relative |
| Trajectories of `batteryModel.m` integrated by Octave's DASPK, 6 cases | voltage within 0.1 uV |
| Complete original toolbox (`startSimulation.m`) in MATLAB, 6 cases | voltage within 9 uV |
| PyBaMM DFN, corrected equations, 1C discharge, 20 / 40 / 80 nodes per layer | voltage RMSE 2.45 / 1.21 / 0.60 mV, temperature within 0.18 / 0.09 / 0.04 K |
| PyBaMM DFN, 2C charge, same meshes | voltage RMSE 3.55 / 1.74 / 0.86 mV |
| acados SQP against IPOPT, same optimal control problem | inputs within 1e-2 A.m-2 |

**Not validated:** measurements of a real cell, and execution on a microcontroller. To
repeat the comparison with MATLAB, which needs LIONSIMBA and sundialsTB, run
`validation/matlab/export_reference.m` and pass the file to `compare_with_matlab.py`. The
results are in `validation/results/matlab.csv`.

### Reduced model against P2D, 900 s

| Start SOC | C-rate (+ charge) | Voltage RMSE [mV] | Largest error [mV] | Plating potential [mV] | Temperature [K] |
|---|---|---|---|---|---|
| 0.9 | -0.1 | 0.1 | 0.4 | 0.2 | 0.00 |
| 0.9 | -1 | 4.6 | 5.2 | 2.7 | 0.62 |
| 0.9 | -2 | 18.4 | 29.8 | 7.6 | 3.31 |
| 0.2 | 0.1 | 0.2 | 0.2 | 0.2 | 0.00 |
| 0.2 | 0.5 | 2.0 | 2.3 | 2.3 | 0.11 |
| 0.2 | 1 | 5.7 | 7.7 | 6.1 | 0.56 |
| 0.2 | 2 | 20.5 | 31.1 | 20.7 | 2.75 |

### Closed-loop fast charging

Plant: P2D model with Fickian diffusion and lumped entropic heat, corrected equations.
Start at SOC 0.2, target 0.8, first guess of the filter 0.3. Measurement noise: 1 mV and
0.1 K (seed 0). Controller: acados SQP-RTI, discrete RK4 with 9 steps per 20 s sample,
Gauss-Newton Hessian, `PARTIAL_CONDENSING_HPIPM`, N = 15, Ts = 20 s. Limits: 0 to 58.46
A.m-2 (2C), 4.2 V, 308.15 K, plating potential above 20 mV. Weights are the defaults of
`ChargingProblem`.

| Change | Time [min] | Final plant SOC | Max T [K] | Min plating potential [mV] | Solve mean / p99 / max [ms] |
|---|---|---|---|---|---|
| nominal | 22.3 | 0.828 | 308.15 | 43.0 | 8.25 / 10.76 / 11.25 |
| N = 5 | 22.0 | 0.833 | 308.15 | 43.5 | 2.44 / 3.75 / 3.77 |
| N = 30 | 22.3 | 0.827 | 308.15 | 42.9 | 13.53 / 18.19 / 18.26 |
| Ts = 10.0, N = 30 | 22.2 | 0.825 | 308.2 | 41.8 | 11.51 / 20.58 / 24.45 |
| Ts = 40.0, N = 8 | 22.7 | 0.827 | 308.15 | 44.7 | 9.4 / 10.29 / 10.31 |
| plant anode diffusivity factor = 0.7 | 22.3 | 0.828 | 308.15 | 42.9 | 6.3 / 7.68 / 8.77 |
| plant anode diffusivity factor = 1.4 | 22.3 | 0.828 | 308.15 | 43.1 | 8.11 / 8.5 / 8.6 |
| first guess of filter = 0.2 | 22.3 | 0.818 | 308.1 | 44.1 | 6.99 / 9.34 / 9.48 |

No solve failed. Times are for an Intel Xeon at 2.10 GHz, Ubuntu 24.04, gcc 13.3 with
`-O1`, while other processes were running, so treat them as rough. Only the temperature
limit was active in these runs.

### Embedded code

`ReducedModel.export_c` writes C without dynamic memory. Step map, outputs and Jacobians
for a 10 s sample, built with `arm-none-eabi-gcc -mcpu=cortex-m7 -Os`: 192 kB flash and at
most 17 kB of work memory in `float`, 230 kB and 34 kB in `double`. This is compiled only;
execution time on hardware is not measured, and the size of an acados solver is not included.

## Limitations

- **Filter bias at high current.** Errors of the reduced model appear as errors in the state
  of charge: up to 0.4% at 0.5C, 1.4% at 1C, and 6 to 8% at 2C constant-current charge. In
  the closed-loop runs above the estimate was up to 5% low, so the plant ended at 0.82 to
  0.83 instead of 0.80. The standard deviation of the filter does not cover this bias.
- The reduced model fails at 3C from low state of charge, when the electrolyte runs out.
- The P2D model stops with `"solver failure"` when an electrode surface becomes full or
  empty, for example in a 2C charge from 20% with x-resolved heat after about 1000 to 1200 s. IDAS
  may print messages before that.
- The default SEI parameters of LIONSIMBA give negligible growth.
- Voltage control is available for single cells only.

## Citation

`CITATION.cff` holds the data to cite this package. The DOI
[10.5281/zenodo.25823929](https://doi.org/10.5281/zenodo.25823929) stands for all versions
and leads to the latest one; Zenodo lists the DOI of each version. Please cite the paper
behind LIONSIMBA too: M. Torchio, L. Magni, R. B. Gopaluni, R. D. Braatz and D. M.
Raimondo, Journal of The Electrochemical Society 163(7), A1192-A1205, 2016,
[doi:10.1149/2.0291607jes](https://doi.org/10.1149/2.0291607jes).

## Development

The port, its tests and its documentation were developed with the assistance of an AI model
(Claude, Anthropic).

## License

MIT, see `LICENSE`. The manual and the textbook are under CC BY 4.0, see `docs/LICENSE`. This package is derived from LIONSIMBA (MIT, `LICENSE-LIONSIMBA`).
PyBaMM, CasADi and acados are dependencies and no code of them is included.
