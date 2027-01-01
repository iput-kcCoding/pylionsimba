"""Run the LG M50 parameters of PyBaMM, with one parameter replaced by a function."""

from __future__ import annotations

import pybamm

import pylionsimba


def diffusivity(sto, T):
    """Negative particle diffusivity [m2.s-1] with an Arrhenius factor."""
    return 3.3e-14 * pybamm.exp(30000 / pybamm.constants.R * (1 / 298.15 - 1 / T))


values = pybamm.ParameterValues("Chen2020")
values["Negative particle diffusivity [m2.s-1]"] = diffusivity
values = pylionsimba.set_initial_soc(values, 1.0)
options = {
    "thermal": "isothermal",
    "particle": "Fickian diffusion",
    "particle mesh": "Chebyshev",
    "MATLAB quirks": "false",
}
model = pylionsimba.LIONSIMBA(options, values)
area = model.param.A_cc  # electrode area of the set [m2]
solution = pylionsimba.Simulation(model).solve(7200, current_density=-5.0 / area, dt=10)
print(f"Area: {area:.4f} m2, 5 A = {5.0 / area:.1f} A.m-2")
print(solution.termination, f"at {solution.t[-1]:.0f} s")
