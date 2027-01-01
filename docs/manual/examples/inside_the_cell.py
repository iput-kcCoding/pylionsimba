"""Plot the electrolyte concentration against the position in the cell."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pybamm

import pylionsimba

values = pybamm.ParameterValues("Torchio2016")
mesh = {"x_p": 20, "x_s": 10, "x_n": 20}
model = pylionsimba.LIONSIMBA({"MATLAB quirks": "false"}, values, mesh)
solution = pylionsimba.Simulation(model).solve(1200, current_density=-29.23, dt=10)

edges, start = [], 0.0
for layer, key in (
    ("Positive electrode", "x_p"),
    ("Separator", "x_s"),
    ("Negative electrode", "x_n"),
):
    end = start + 1e6 * values[f"{layer} thickness [m]"]
    layer_edges = np.linspace(start, end, mesh[key] + 1)
    edges.append((layer_edges[1:] + layer_edges[:-1]) / 2)
    start = end
x = np.concatenate(edges)  # centres of the volumes [um]

concentration = solution["Electrolyte concentration [mol.m-3]"]
figure, ax = plt.subplots(figsize=(4.4, 2.5), layout="constrained")
for time, color in ((10, "#9EC5F4"), (100, "#257DE0"), (1200, "#0B3C7A")):
    ax.plot(x, concentration(time), color=color, label=f"{time} s")
ax.set(
    xlabel="Distance from the positive collector [$\\mu$m]",
    ylabel="Concentration [mol m$^{-3}$]",
)
ax.legend(frameon=False)
figure.savefig("inside_the_cell.pdf")
