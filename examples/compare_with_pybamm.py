"""One parameter set in LIONSIMBA and in PyBaMM's DFN and SPMe models."""

from __future__ import annotations

import pybamm
from plotting import plot_panels

import pylionsimba

CURRENT_DENSITY = -29.23


def main():
    values = pybamm.ParameterValues("Torchio2016")
    options = {
        "thermal": "isothermal",
        "edge values": "extrapolated",
        "MATLAB quirks": "false",
    }
    mesh = {"x_p": 40, "x_s": 40, "x_n": 40}
    model = pylionsimba.LIONSIMBA(options, values, mesh)
    solution = pylionsimba.Simulation(model).solve(
        3000, current_density=CURRENT_DENSITY, dt=10
    )
    minutes = solution.t[1:] / 60
    voltage = solution["Voltage [V]"].entries[1:]
    voltages = {"LIONSIMBA": (minutes, voltage)}
    errors = {"LIONSIMBA": (minutes, 0 * voltage)}
    # PyBaMM uses amps and a positive sign on discharge
    values["Current function [A]"] = -CURRENT_DENSITY * model.param.A_cc
    for name, pybamm_model in (
        ("PyBaMM DFN", pybamm.lithium_ion.DFN()),
        ("PyBaMM SPMe", pybamm.lithium_ion.SPMe()),
    ):
        reference = pybamm.Simulation(
            pybamm_model,
            parameter_values=values,
            var_pts={**mesh, "r_p": 6, "r_n": 6},
            solver=pybamm.IDAKLUSolver(),
        ).solve([0, 3000], t_interp=solution.t)
        entries = reference["Terminal voltage [V]"](solution.t[1:])
        voltages[name] = minutes, entries
        errors[name] = minutes, 1e3 * (voltage - entries)
    plot_panels(
        [("Voltage [V]", voltages), ("Difference [mV]", errors)],
        "compare_with_pybamm",
    )


if __name__ == "__main__":
    main()
