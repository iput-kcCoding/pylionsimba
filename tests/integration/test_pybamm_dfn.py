from __future__ import annotations

import numpy as np
import pybamm
import pytest

import pylionsimba

pytestmark = pytest.mark.integration

CASES = [
    # thermal, parameter set, current density [A.m-2], voltage tolerance [V]
    ("isothermal", "Torchio2016", -30.0, 2e-3),
    ("x-full", "Torchio2016", 30.0, 2e-3),
    ("isothermal", "Chen2020", -20.0, 1e-3),
]


class TestAgainstPyBaMM:
    @pytest.mark.parametrize("thermal, name, current_density, tolerance", CASES)
    def test_dfn(self, thermal, name, current_density, tolerance):
        values = pybamm.ParameterValues(name)
        if name == "Torchio2016":
            values = pylionsimba.set_initial_soc(values, 0.5)
        mesh = {"x_p": 40, "x_s": 40, "x_n": 40}
        options = {
            "thermal": thermal,
            "particle": "Fickian diffusion",
            "particle mesh": "Chebyshev",
            "edge values": "extrapolated",
            "MATLAB quirks": "false",
        }
        model = pylionsimba.LIONSIMBA(options, values, {**mesh, "r_p": 12, "r_n": 12})
        solution = pylionsimba.Simulation(model, 1e-7, 1e-7).solve(
            1200, current_density=current_density, dt=60, check_events=False
        )
        # PyBaMM currents are positive on discharge
        values["Current function [A]"] = -current_density * model.param.A_cc
        reference = pybamm.Simulation(
            pybamm.lithium_ion.DFN({"thermal": thermal, "heat of mixing": "false"}),
            parameter_values=values,
            var_pts={**mesh, "r_p": 6, "r_n": 6},
            solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-7),
        ).solve([0, 1200], t_interp=solution.t)
        # Skip the first instant, where fast particle transients dominate
        difference = (
            solution["Voltage [V]"].entries
            - reference["Terminal voltage [V]"](solution.t)
        )[1:]
        assert np.sqrt(np.mean(difference**2)) < tolerance
        T = solution["Cell temperature [K]"].entries
        T_reference = reference["Volume-averaged cell temperature [K]"](solution.t)
        assert np.abs(np.atleast_2d(T).mean(axis=0) - T_reference).max() < 0.2
