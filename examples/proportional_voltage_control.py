"""Charging with voltage feedback, for a cell and a pack (Proportional_voltage_*.m)."""

from __future__ import annotations

import pybamm
from plotting import plot_panels

import pylionsimba

GAIN = 100.0
REFERENCE_VOLTAGE = 4.15


def make_cell():
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.2)
    values["Upper state of charge cut-off"] = 1.0
    return pylionsimba.LIONSIMBA(parameter_values=values)


def main():
    cell = pylionsimba.Simulation(make_cell()).solve(
        6000, current_density=lambda t, V: GAIN * (REFERENCE_VOLTAGE - V), dt=10
    )
    pack_model = pylionsimba.SeriesPack([make_cell(), make_cell()])
    pack = pylionsimba.Simulation(pack_model).solve(
        6000, current_density=lambda t, V: GAIN * (REFERENCE_VOLTAGE - V / 2), dt=10
    )
    cases = (
        ("Single cell", cell, "{}", 1),
        ("Two cells in series", pack, "Cell 1 {}", 2),
    )
    voltage, current, temperature, soc = {}, {}, {}, {}
    for label, solution, prefix, n_cells in cases:
        print(f"{label}: {solution.termination}")
        minutes = solution.t / 60

        def get(name, solution=solution, prefix=prefix):
            name = name if prefix == "{}" else name[0].lower() + name[1:]
            return solution[prefix.format(name)].entries

        voltage[label] = minutes, solution["Voltage [V]"].entries / n_cells
        current[label] = minutes, get("Current density [A.m-2]")
        temperature[label] = minutes, get("Cell temperature [K]")[-1]
        soc[label] = minutes, get("State of charge")
    plot_panels(
        [
            ("Voltage per cell [V]", voltage, REFERENCE_VOLTAGE),
            ("Current density [A m$^{-2}$]", current),
            ("Temperature [K]", temperature),
            ("State of charge", soc),
        ],
        "proportional_voltage_control",
    )


if __name__ == "__main__":
    main()
