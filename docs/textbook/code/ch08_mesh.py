"""Chapter 8: convergence of the finite-volume scheme."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import C_E, CORRECTED, ONE_C, VOLTAGE, get_values, mesh, panels, record, save, table

counts = (5, 10, 20, 40, 80, 160)


def solve(points, edge):
    options = {**CORRECTED, "thermal": "isothermal", "edge values": edge}
    model = pylionsimba.LIONSIMBA(options, get_values(0.8), mesh(points, 10))
    return pylionsimba.Simulation(model, 1e-9, 1e-9).solve(1200, current_density=-ONE_C, dt=60, check_events=False)


voltage, salt, seconds = {}, {}, {}
for edge in ("centroid", "extrapolated"):
    runs = [solve(n, edge) for n in counts]
    voltage[edge] = np.array([r[VOLTAGE].entries[-1] for r in runs])
    # Concentration at the positive collector, extrapolated to the boundary
    salt[edge] = np.array([1.5 * r[C_E].entries[0, -1] - 0.5 * r[C_E].entries[1, -1] for r in runs])
    seconds[edge] = [r.solve_time for r in runs]
# Richardson extrapolation of the second-order variant gives the reference
fine = voltage["extrapolated"]
orders = {k: np.log2(np.abs(np.diff(v)[:-1] / np.diff(v)[1:])) for k, v in voltage.items()}
order_salt = np.log2(np.abs(np.diff(salt["centroid"])[:-1] / np.diff(salt["centroid"])[1:]))
p = orders["extrapolated"][-1]
reference = fine[-1] + (fine[-1] - fine[-2]) / (2**p - 1)
error = {k: 1e3 * np.abs(v - reference) for k, v in voltage.items()}
salt_reference = salt["centroid"][-1] + (salt["centroid"][-1] - salt["centroid"][-2]) / (2 ** order_salt[-1] - 1)
figure, (a, b) = panels(2, height=2.1)
for (edge, e), style in zip(error.items(), ("-o", "--s"), strict=True):
    a.loglog(counts, e, style, ms=4, label=edge)
a.loglog(counts, error["centroid"][0] * 5 / np.array(counts), color="#6b7780", ls=":", label="order 1")
a.loglog(
    counts, error["extrapolated"][1] * (10 / np.array(counts)) ** 2, color="#6b7780", ls="-.", lw=0.9, label="order 2"
)
a.set(title="Error of the voltage [mV]", xlabel="Nodes per layer")
a.legend()
b.loglog(counts, np.abs(salt["centroid"] - salt_reference), "-o", ms=4)
b.loglog(
    counts,
    np.abs(salt["centroid"] - salt_reference)[1] * (10 / np.array(counts)) ** 2,
    color="#6b7780",
    ls="-.",
    lw=0.9,
)
b.set(title="Error of $c_e$ at the positive collector [mol m$^{-3}$]", xlabel="Nodes per layer")
for axis in (a, b):
    axis.set_xticks(counts, counts)
    axis.minorticks_off()
save(figure, "mesh")
table(
    "mesh",
    [
        [str(n), f"{error['centroid'][i]:.2f}", f"{error['extrapolated'][i]:.3f}", f"{seconds['centroid'][i]:.2f}"]
        for i, n in enumerate(counts)
    ],
)
record(
    "ch08_mesh",
    voltage=voltage,
    orders=orders,
    order_salt=order_salt,
    error_mV=error,
    salt_error=np.abs(salt["centroid"] - salt_reference),
    seconds=seconds,
)
