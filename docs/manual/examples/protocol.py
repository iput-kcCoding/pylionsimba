"""Rest, constant-current and constant-voltage charge with different stop rules."""

from __future__ import annotations

import pybamm

import pylionsimba


def make_simulation(stop_rules):
    """Return a simulation of the cell at 20 % with its own stop rules."""
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.2)
    values.update({"Upper state of charge cut-off": 1.0, **stop_rules})
    model = pylionsimba.LIONSIMBA({"MATLAB quirks": "false"}, values)
    return pylionsimba.Simulation(model)


charge = make_simulation({"Upper voltage cut-off [V]": 4.1})
hold = make_simulation({})

solution = charge.solve(600, current_density=0.0, dt=10)
solution += charge.solve(
    7200, current_density=29.23, initial_state=solution.last_state, dt=10
)
print("Constant current:", solution.termination, f"at {solution.t[-1]:.0f} s")
solution += hold.solve(1200, voltage=4.1, initial_state=solution.last_state, dt=10)
print("Constant voltage:", solution.termination, f"at {solution.t[-1]:.0f} s")
print(f"State of charge: {solution['State of charge'].entries[-1]:.3f}")
print(f"Last current: {solution['Current density [A.m-2]'].entries[-1]:.1f} A.m-2")
