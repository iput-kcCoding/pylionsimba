"""Finite differences and Chebyshev collocation (solidPhaseDiffusionSchemes.m)."""

from __future__ import annotations

from plotting import get_curves, plot_panels

import pylionsimba


def main():
    solutions = {}
    for label, mesh in (("Finite differences", "uniform"), ("Chebyshev", "Chebyshev")):
        options = {"particle": "Fickian diffusion", "particle mesh": mesh}
        simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA(options))
        solutions[label] = simulation.solve(1e4, current_density=-15.0, dt=10)
        print(f"{label}: {solutions[label].solve_time:.2f} s")
    surface = "Particle surface concentration [mol.m-3]"
    plot_panels(
        [
            ("Voltage [V]", get_curves(solutions, "Voltage [V]")),
            ("Temperature [K]", get_curves(solutions, "Cell temperature [K]", -1)),
            (
                "$c_{s,p}$ surface [mol m$^{-3}$]",
                get_curves(solutions, surface, 0),
            ),
            (
                "$c_{s,n}$ surface [mol m$^{-3}$]",
                get_curves(solutions, surface, -1),
            ),
        ],
        "solid_diffusion_schemes",
    )


if __name__ == "__main__":
    main()
