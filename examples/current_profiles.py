"""Piecewise-constant and continuous currents (CarCycling and custom profiles)."""

from __future__ import annotations

import casadi
from plotting import get_curves, plot_panels

import pylionsimba


def main():
    mesh = {"x_p": 30, "x_s": 30, "x_n": 30}
    simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA(var_pts=mesh))
    # Profiles of CarCycling_example1.m and CarCycling_example2.m
    profile = pylionsimba.PiecewiseConstant(
        durations=[50, 10, 150, 200, 5, 200, 10],
        values=[-29.5, 14.75, -14.75, -29.5, -58.0, -29.5, 14.75],
    )
    second_profile = pylionsimba.PiecewiseConstant(
        durations=[50, 10, 150, 200, 5, 200, 10],
        values=[-29.5, 14.75, -14.75, -29.5, -58.0, -37.5, 14.75],
    )
    solutions = {
        "Drive cycle 1": simulation.solve(625, current_density=profile),
        "Drive cycle 2": simulation.solve(625, current_density=second_profile),
        "Sine": simulation.solve(
            625, current_density=lambda t, V: 30 * casadi.sin(t / 100)
        ),
    }
    plot_panels(
        [
            ("Voltage [V]", get_curves(solutions, "Voltage [V]")),
            (
                "Current density [A m$^{-2}$]",
                get_curves(solutions, "Current density [A.m-2]"),
            ),
            ("Temperature [K]", get_curves(solutions, "Cell temperature [K]", -1)),
            ("State of charge", get_curves(solutions, "State of charge")),
        ],
        "current_profiles",
    )


if __name__ == "__main__":
    main()
