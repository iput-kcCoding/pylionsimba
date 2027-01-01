"""Estimate the state of charge of a simulated cell from voltage and temperature."""

from __future__ import annotations

import numpy as np
import pybamm

import pylionsimba
from pylionsimba.control import ExtendedKalmanFilter

DT = 10.0  # sample time [s]
values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.8)
options = {"thermal": "lumped with entropic heat", "MATLAB quirks": "false"}
cell = pylionsimba.Simulation(pylionsimba.LIONSIMBA(options, values))

model = pylionsimba.ReducedModel("Torchio2016")
estimator = ExtendedKalmanFilter(model, dt=DT, initial_soc=0.6)
rng = np.random.default_rng(0)
solution, current = cell.solve(1.0, current_density=0.0), 0.0
for k in range(120):
    voltage = solution["Voltage [V]"].entries[-1] + rng.normal(0, 1e-3)
    temperature = solution["Cell temperature [K]"].entries[0, -1] + rng.normal(0, 0.1)
    # The voltage was measured while the previous current was flowing
    estimator.update(voltage, temperature, current)
    if k in (0, 10, 119):
        true_soc = solution["State of charge"].entries[-1]
        print(f"{k:3d}  true {true_soc:.3f}  estimate {estimator.soc:.3f}")
    current = -14.6 if k % 20 < 10 else 0.0
    solution = cell.solve(
        DT, current_density=current, initial_state=solution.last_state
    )
    estimator.predict(current)
