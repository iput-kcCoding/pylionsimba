# Porting notes

Source: `lionsimbatoolbox/LIONSIMBA`, commit `d1cf29a4dcfa8e7824fc2416ac3e6ec760bb9b66`.

## Defects in the original equations

The option `"MATLAB quirks": "true"` (default) keeps these so that results equal the
toolbox. `"false"` corrects them. Use `"false"` for new studies.

| # | Where | Defect | Effect |
|---|---|---|---|
| 1 | `heatGenerationRates.m` l. 62-66, `thermalModel_pde.m` l. 56-60 | The diffusion term of the ohmic heat, `2RTκ(1-t+)/F · dc_e/dx / c_e · dφ_e/dx`, has a plus sign. The charge balance of the same toolbox requires a minus sign. | Irreversible heat is 2.4 to 2.7 times the electrical loss at 1C (10 nodes per layer). Temperature rise after 600 s of 1C discharge: 4.6 K instead of 2.9 K. |
| 2 | `thermalModel_lumped.m`, second lumped version | The entropic heat changes sign on discharge. | Reversible heat has the wrong sign on discharge. |
| 3 | `ThermalDerivatives.m` l. 141 | `dc_e/dx` in the negative electrode is divided by the spacing of the positive electrode. | Error in the ohmic heat if the two spacings differ. |
| 4 | `thermalModel_pde.m` l. 227 | In power mode the current is divided by the voltage a second time in the collector heat. | Negligible. Found by reading the code. |
| 5 | State of charge with Fickian diffusion | The radial average is not weighted by volume. | The state of charge is biased while particles have gradients. |

Evidence for number 1: with the corrected sign the total heat converges to `I V` minus the
stored electrochemical power as the mesh is refined
(`tests/integration/test_energy_balance.py`), and the temperature converges to that of
PyBaMM (`validation/results/pybamm_dfn.csv`). With the original sign neither happens.

## Behaviour that differs from MATLAB on purpose

- The ambient temperature is separate from the Arrhenius reference temperature. MATLAB
  uses `Tref` for both.
- The isothermal mode of MATLAB silently uses another conductivity law, about five times
  lower. It is the separate parameter set `Torchio2016_isothermal`, and is the default for
  `"thermal": "isothermal"` only if no parameter set is given.
- State of charge is a fraction between 0 and 1, not a percentage.
- Initial algebraic states come from a damped Newton method instead of `fsolve`.
- The Jacobian always comes from CasADi.

## Not ported

- The user hook `SOC_estimation_function`. Use `ExtendedKalmanFilter` or
  `solution["State of charge"]`.
- `daeFormulation = 2`, the interface to a user-supplied Jacobian, and support for Octave.

## Name map

| MATLAB | Python |
|---|---|
| `Parameters_init(soc)` | `pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), soc / 100)` |
| `startSimulation(t0, tf, init, I, param)` | `Simulation(model).solve(tf, t_start=t0, current_density=I, initial_state=...)` |
| `OperatingMode` 1 / 2 / 3 | `current_density=` / `power_density=` / `voltage=` |
| `OperatingMode` 4 / 5 | a function `f(t, V)` or `PiecewiseConstant` as the control |
| `TemperatureEnabled` 0 / 1 / 2 | `"thermal"`: `"isothermal"` / `"x-full"` / `"lumped"` |
| `lumped_thermal_version = 2` | `"thermal": "lumped with entropic heat"` |
| `SolidPhaseDiffusion` 1 / 2 / 3 | `"particle"`: `"quadratic profile"` / `"quartic profile"` / `"Fickian diffusion"` |
| `SolidPhaseDiffusionNumericalScheme = 2` | `"particle mesh": "Chebyshev"` |
| `EnableAgeing = 1` | `"SEI": "tafel"` |
| `edge_values = 2` | `"edge values": "extrapolated"` |
| `Np, Ns, Nn, Nal, Ncu, Nr_p, Nr_n` | `var_pts` keys `x_p, x_s, x_n, x_cp, x_cn, r_p, r_n` |
| several `param{i}` | `SeriesPack([model_1, model_2, ...])` |
| `CutoffVoltage`, `CutoverVoltage` | `"Lower voltage cut-off [V]"`, `"Upper voltage cut-off [V]"` |
| `CutoffSOC`, `CutoverSOC` | `"Lower state of charge cut-off"`, `"Upper state of charge cut-off"` |
| `results.Phis{1}`, `Phie`, `ce` | `solution["Electrode potential [V]"]`, `"Electrolyte potential [V]"`, `"Electrolyte concentration [mol.m-3]"` |
| `results.Voltage{1}`, `SOC`, `Temperature` | `"Voltage [V]"`, `"State of charge"`, `"Cell temperature [K]"` |

Arrays have shape `(nodes, times)`, as in PyBaMM. MATLAB uses `(times, nodes)`.

## Reduced model

`ReducedModel` is an explicit ODE with one quartic particle per electrode, electrolyte
volumes, one lumped temperature and one cosine mode per electrode for the uneven
stoichiometry. With `R` the local resistance of kinetics and particle diffusion, `A = a
L^2 / kappa` and `nu^2 = A / R`, the reaction follows `nu cosh(nu (1 - z)) / sinh(nu)`,
where `z` runs from the separator to the collector. Mode `k` adds `-(U' m_k + chi (ln
c_e)_k) / (R + A / (k pi)^2)`, where `U'` is the slope of the open-circuit potential, `m_k`
the mode of the stoichiometry and `chi = 2 R_g T (1 - t+) / F`. This is a linearisation
derived for this package. Its accuracy is only established by the comparison with the P2D
model in the README.
