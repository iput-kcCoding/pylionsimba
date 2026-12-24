"""Three different cells in series (multipleCells.m)."""

from __future__ import annotations

import pybamm
from plotting import plot_panels

import pylionsimba


def main():
    values = [pybamm.ParameterValues("Torchio2016") for _ in range(3)]
    values[0]["Initial concentration in negative electrode [mol.m-3]"] *= 0.95
    values[1]["Positive electrode thickness [m]"] *= 2
    cells = [pylionsimba.LIONSIMBA(parameter_values=value) for value in values]
    pack = pylionsimba.Simulation(pylionsimba.SeriesPack(cells))
    solution = pack.solve(1e4, current_density=-30.0, dt=10)
    print(f"End of discharge: {solution.termination} at {solution.t[-1]:.0f} s")
    minutes = solution.t / 60

    def get(name, node=None):
        curves = {}
        for k in (1, 2, 3):
            entries = solution[f"Cell {k} {name}"].entries
            curves[f"Cell {k}"] = minutes, entries if node is None else entries[node]
        return curves

    plot_panels(
        [
            ("Cell voltage [V]", get("voltage [V]")),
            ("Temperature [K]", get("cell temperature [K]", -1)),
            (
                "Anode-end $c_e$ [mol m$^{-3}$]",
                get("electrolyte concentration [mol.m-3]", -1),
            ),
            ("State of charge", get("state of charge")),
        ],
        "series_pack",
    )


if __name__ == "__main__":
    main()
