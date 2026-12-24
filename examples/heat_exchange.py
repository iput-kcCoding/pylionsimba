"""Discharge with different heat transfer coefficients (different_heat_exchange.m)."""

from __future__ import annotations

import pybamm
from plotting import get_curves, plot_panels

import pylionsimba


def main():
    solutions = {}
    for h in (0.01, 1.0, 100.0):
        values = pybamm.ParameterValues("Torchio2016")
        for electrode in ("Negative", "Positive"):
            name = "current collector surface heat transfer coefficient [W.m-2.K-1]"
            values[f"{electrode} {name}"] = h
        simulation = pylionsimba.Simulation(
            pylionsimba.LIONSIMBA(parameter_values=values)
        )
        solutions[f"h = {h:g} W m$^{{-2}}$ K$^{{-1}}$"] = simulation.solve(
            1e4, current_density=-30.0, dt=10
        )
    plot_panels(
        [
            ("Temperature [K]", get_curves(solutions, "Cell temperature [K]", -1)),
            ("Voltage [V]", get_curves(solutions, "Voltage [V]")),
        ],
        "heat_exchange",
    )


if __name__ == "__main__":
    main()
