"""Chapter 10: structure, stiffness and tolerances of the differential-algebraic system."""

from __future__ import annotations

import casadi
import numpy as np

import pylionsimba
from bookutils import (
    CORRECTED,
    ONE_C,
    TEMPERATURE,
    VOLTAGE,
    WIDTH,
    get_values,
    mesh,
    plt,
    record,
    rms,
    save,
    table,
)

options = {**CORRECTED, "particle": "quartic profile", "particle mesh": "uniform", "thermal": "lumped"}
model = pylionsimba.LIONSIMBA(options, get_values(0.6), mesh(10))
solution = pylionsimba.Simulation(model).solve(600, current_density=-ONE_C)
u = casadi.SX.sym("u")
model.build("current", lambda i, v: i - u)
f = casadi.vertcat(*model.rhs_in_order())
g = model.concatenate(model.algebraic)
# snippet: index
w = casadi.vertcat(model.x, model.z)
jacobian = casadi.Function("J", [model.x, model.z, u], [casadi.jacobian(casadi.vertcat(f, g), w)])
J = np.array(jacobian(solution.x[-1], solution.z[-1], -29.23))
n = model.x.shape[0]
f_x, f_z, g_x, g_z = J[:n, :n], J[:n, n:], J[n:, :n], J[n:, n:]
scaled = g_z * model.z_scale  # the rank is judged in scaled variables
condition = np.linalg.cond(scaled / np.abs(scaled).max(axis=1, keepdims=True))
rates = np.linalg.eigvals(f_x - f_z @ np.linalg.solve(g_z, g_x))
# snippet: end
# States without dynamics (film growth, lumped temperature copies) give zero rates
real = np.sort(-rates.real)
active = real[real > 1e-7]
figure, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
pattern = np.array(casadi.DM(jacobian.sparsity_out(0), 1)) != 0
a.spy(pattern, markersize=1.1, color="#257de0")
a.axhline(n - 0.5, color="#f47230", lw=0.8)
a.axvline(n - 0.5, color="#f47230", lw=0.8)
a.set_title("Non-zero elements of the Jacobian", pad=12)
a.grid(False)
b.semilogy(np.arange(active.size) + 1, 1 / active[::-1], ".", ms=5)
b.set(title="Time constants of the linearised model [s]", xlabel="Mode")
save(figure, "dae")

rows, work = [], {}
case = {"current_density": -ONE_C, "dt": 10, "check_events": False}
full = pylionsimba.LIONSIMBA(CORRECTED, get_values(0.8), mesh(20))
best = pylionsimba.Simulation(full, 1e-9, 1e-9).solve(1800, **case)
assert best.t.size == 181  # no step of the solver had to be repeated
for tolerance in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    simulation = pylionsimba.Simulation(full, tolerance, tolerance)
    simulation.solve(1800, **case)
    run = simulation.solve(1800, **case)
    grid = best.t
    e_v = 1e6 * rms(run[VOLTAGE](grid) - best[VOLTAGE](grid))
    e_t = 1e3 * np.abs(run[TEMPERATURE](grid) - best[TEMPERATURE](grid)).max()
    work[tolerance] = e_v, e_t, run.solve_time
    exponent = round(np.log10(tolerance))
    rows.append([f"$10^{{{exponent}}}$", f"{e_v:.3g}", f"{e_t:.2g}", f"{run.solve_time:.2f}"])
table("tolerance", rows)

values = get_values(0.3, **{"Upper voltage cut-off [V]": 4.1})
event_model = pylionsimba.LIONSIMBA(CORRECTED, values, mesh(20))
events = {}
for dt in (1.0, 10.0, 60.0):
    run = pylionsimba.Simulation(event_model, 1e-8, 1e-8).solve(7200, current_density=ONE_C, dt=dt)
    overshoot = (
        1.5 * run["Electrode potential [V]"].entries[0, -1] - 0.5 * run["Electrode potential [V]"].entries[1, -1]
    )
    overshoot -= (
        1.5 * run["Electrode potential [V]"].entries[-1, -1] - 0.5 * run["Electrode potential [V]"].entries[-2, -1]
    )
    events[dt] = {"time": run.t[-1], "voltage_error_uV": 1e6 * (overshoot - 4.1), "end": run.termination}
record(
    "ch10_dae",
    size=[n, g.shape[0]],
    nonzeros=int(pattern.sum()),
    share=pattern.mean(),
    condition=condition,
    slowest=1 / active[0],
    fastest=1 / active[-1],
    ratio=active[-1] / active[0],
    zero_rates=int((real <= 1e-7).sum()),
    largest_imaginary_part=np.abs(rates.imag).max(),
    growing=real[0],
    events=events,
    tolerance={str(k): v for k, v in work.items()},
)
