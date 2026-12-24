"""Discharge, rest, constant-current and constant-voltage charge (CC_CV_charge.m)."""

from __future__ import annotations

import pybamm
from plotting import get_curves, plot_panels

import pylionsimba

ONE_C = 29.23


def make_simulation(cut_offs):
    values = pybamm.ParameterValues("Torchio2016")
    values.update(cut_offs)
    options = {"particle": "Fickian diffusion"}
    return pylionsimba.Simulation(pylionsimba.LIONSIMBA(options, values))


def main():
    discharge = make_simulation({"Lower state of charge cut-off": 0.2})
    charge = make_simulation({"Upper voltage cut-off [V]": 4.17})
    hold = make_simulation({})

    solution = discharge.solve(1e4, current_density=-25.0, dt=10)
    solution += charge.solve(
        5000, current_density=0.0, initial_state=solution.last_state, dt=10
    )
    solution += charge.solve(
        1e4, current_density=1.5 * ONE_C, initial_state=solution.last_state, dt=5
    )
    print(f"End of constant current: {solution.termination}")
    voltage = solution["Voltage [V]"].entries[-1]
    solution += hold.solve(
        1e4, voltage=voltage, initial_state=solution.last_state, dt=10
    )
    print(f"End of constant voltage: {solution.termination}")
    curves = {"": solution}
    plot_panels(
        [
            ("Voltage [V]", get_curves(curves, "Voltage [V]")),
            (
                "Current density [A m$^{-2}$]",
                get_curves(curves, "Current density [A.m-2]"),
            ),
            ("State of charge", get_curves(curves, "State of charge")),
            ("Temperature [K]", get_curves(curves, "Cell temperature [K]", -1)),
        ],
        "cc_cv_charge",
    )


if __name__ == "__main__":
    main()
