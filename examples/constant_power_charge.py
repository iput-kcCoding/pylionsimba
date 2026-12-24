"""Charge from 20% at 120 W/m2 (const_power_charging.m)."""

from __future__ import annotations

import pybamm
from plotting import get_curves, plot_panels

import pylionsimba


def main():
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.2)
    mesh = {"x_p": 30, "x_s": 30, "x_n": 30}
    model = pylionsimba.LIONSIMBA(parameter_values=values, var_pts=mesh)
    solution = pylionsimba.Simulation(model).solve(5e4, power_density=120.0, dt=10)
    print(f"End of charge: {solution.termination} at {solution.t[-1]:.0f} s")
    curves = {"": solution}
    plot_panels(
        [
            ("Voltage [V]", get_curves(curves, "Voltage [V]")),
            (
                "Current density [A m$^{-2}$]",
                get_curves(curves, "Current density [A.m-2]"),
            ),
            ("Temperature [K]", get_curves(curves, "Cell temperature [K]", -1)),
            ("State of charge", get_curves(curves, "State of charge")),
        ],
        "constant_power_charge",
    )


if __name__ == "__main__":
    main()
