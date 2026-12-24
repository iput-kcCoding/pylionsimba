from __future__ import annotations

import numpy as np
import pybamm
import pytest

import pylionsimba

pytestmark = pytest.mark.integration


def get_heat_ratio(quirks, points, current_density=-30.0):
    """Irreversible heat in the model divided by the electrical loss."""
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.5)
    var_pts = {"x_p": points, "x_s": points, "x_n": points}
    model = pylionsimba.LIONSIMBA({"MATLAB quirks": quirks}, values, var_pts)
    solution = pylionsimba.Simulation(model, 1e-8, 1e-8).solve(
        600, current_density=current_density, dt=60
    )

    def last(name):
        return solution[name].entries[..., -1]

    heat = model.widths @ (
        last("Irreversible electrochemical heating [W.m-3]")
        + last("Ohmic heating [W.m-3]")
    )
    flux = last("Intercalation flux [mol.m-2.s-1]")
    stored = 0.0
    for name, electrode, part in (
        ("positive", model.param.p, slice(0, points)),
        ("negative", model.param.n, slice(points, None)),
    ):
        potential = last(f"{name.capitalize()} electrode open-circuit potential [V]")
        stored += electrode.a * model.dx[name] * flux[part] @ potential
    loss = current_density * last("Voltage [V]") - model.param.F * stored
    return heat / loss


class TestEnergyBalance:
    def test_corrected_heat_converges_to_electrical_loss(self):
        errors = np.array([get_heat_ratio("false", n) - 1 for n in (10, 20, 40)])
        assert np.all(np.diff(np.abs(errors)) < 0)
        assert abs(errors[-1]) < 0.06

    def test_matlab_heat_does_not(self):
        assert get_heat_ratio("true", 40) > 2
