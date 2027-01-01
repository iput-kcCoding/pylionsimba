"""Solve one fast-charging problem and inspect the plan."""

from __future__ import annotations

import pylionsimba
from pylionsimba.control import ChargingController, ChargingProblem

model = pylionsimba.ReducedModel("Torchio2016")
problem = ChargingProblem(
    dt=20.0,
    horizon=15,
    max_current_density=58.46,
    max_voltage=4.2,
    max_temperature=308.15,
    min_plating_potential=0.02,
)
controller = ChargingController(model, problem)
state = model.get_initial_state(soc=0.72, T=308.0)
result = controller.solve(state, previous_current_density=50.0)
print(result.success, result.status, result.iterations)
print("Apply now:", round(result.current_density, 2), "A.m-2")
print("Plan:", result.inputs.round(1)[:6])
