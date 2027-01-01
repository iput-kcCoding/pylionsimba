"""Chapter 13: cost and error of the particle options in the complete cell model."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import CORRECTED, VOLTAGE, get_values, mesh, panels, record, rms, save, table

PULSES = pylionsimba.PiecewiseConstant([60, 30, 60, 30, 300, 120], [-58.0, 0.0, 29.0, 0.0, -29.0, 0.0])
CASES = {
    "quadratic profile": ({"particle": "quadratic profile", "particle mesh": "uniform"}, 1),
    "quartic profile": ({"particle": "quartic profile", "particle mesh": "uniform"}, 1),
    "finite differences, 10": ({"particle mesh": "uniform"}, 10),
    "finite differences, 20": ({"particle mesh": "uniform"}, 20),
    "Chebyshev, 6": ({}, 6),
    "Chebyshev, 10": ({}, 10),
    "Chebyshev, 24": ({}, 24),
}
solutions = {}
for label, (options, radial) in CASES.items():
    model = pylionsimba.LIONSIMBA({**CORRECTED, "thermal": "isothermal", **options}, get_values(0.5), mesh(20, radial))
    simulation = pylionsimba.Simulation(model, 1e-8, 1e-8)
    simulation.solve(600, current_density=PULSES)
    solutions[label] = simulation.solve(600, current_density=PULSES)
grid = np.arange(1.0, 601.0)
reference = solutions["Chebyshev, 24"][VOLTAGE](grid)
rows, errors = [], {}
figure, (a, b) = panels(2, height=2.1)
a.plot(grid, reference)
a.set(title="Voltage of the pulse test [V]", xlabel="Time [s]")
for label, s in solutions.items():
    e = 1e3 * (s[VOLTAGE](grid) - reference)
    errors[label] = rms(e), np.abs(e).max()
    if label in ("quadratic profile", "quartic profile", "Chebyshev, 6"):
        b.plot(grid, e, label=label)
    if label != "Chebyshev, 24":
        rows.append([label, str(s.model.x.shape[0]), f"{rms(e):.3f}", f"{np.abs(e).max():.2f}", f"{s.solve_time:.2f}"])
b.set(title="Error [mV]", xlabel="Time [s]")
b.legend()
save(figure, "schemes")
table("schemes", rows)
record("ch13_schemes", errors=errors, seconds={k: s.solve_time for k, s in solutions.items()})
