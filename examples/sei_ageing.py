"""Growth of the SEI film during a charge at two rates."""

from __future__ import annotations

import pybamm
from plotting import get_curves, plot_panels

import pylionsimba


def main():
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.2)
    model = pylionsimba.LIONSIMBA({"SEI": "tafel"}, values)
    simulation = pylionsimba.Simulation(model)
    solutions = {
        f"{rate:g}C": simulation.solve(2 * 3600, current_density=29.23 * rate, dt=20)
        for rate in (0.5, 1.0)
    }
    film = {
        label: (x, 1e15 * y)
        for label, (x, y) in get_curves(solutions, "SEI film growth [m]", 0).items()
    }
    plot_panels(
        [
            ("Voltage [V]", get_curves(solutions, "Voltage [V]")),
            ("Film growth [fm]", film),
        ],
        "sei_ageing",
    )


if __name__ == "__main__":
    main()
