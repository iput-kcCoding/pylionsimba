"""Discharge rates with and without heating (different_c_rates.m, isothermal_*.m)."""

from __future__ import annotations

from plotting import get_curves, plot_panels

import pylionsimba


def main():
    solutions = {}
    for thermal in ("x-full", "isothermal"):
        simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA({"thermal": thermal}))
        solutions[thermal] = {
            f"{current:g} A m$^{{-2}}$": simulation.solve(
                1e4, current_density=-current, dt=10
            )
            for current in (15.0, 30.0, 60.0)
        }
        for label, solution in solutions[thermal].items():
            print(f"{thermal}, {label}: {solution.termination}")
    plot_panels(
        [
            ("Voltage, x-full [V]", get_curves(solutions["x-full"], "Voltage [V]")),
            (
                "Temperature [K]",
                get_curves(solutions["x-full"], "Cell temperature [K]", -1),
            ),
            (
                "Voltage, isothermal [V]",
                get_curves(solutions["isothermal"], "Voltage [V]"),
            ),
        ],
        "c_rates",
    )


if __name__ == "__main__":
    main()
