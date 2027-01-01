"""Chapter 21: one problem, three solvers."""

from __future__ import annotations

import numpy as np

from bookutils import panels, record, save, table
from closed_loop import BUILD, WARM, charge_mpc, get_controller, get_plant, summarise
from pylionsimba.control import AcadosChargingController, ChargingController

sqp, rti = get_controller(WARM, "sqp", rti=False), get_controller(WARM, "rti")
model = sqp.model
# The same problem at the states that a charge visits
rng = np.random.default_rng(1)
differences, costs, iterations = [], [], []
for _ in range(15):
    soc, temperature = rng.uniform(0.2, 0.75), rng.uniform(298.15, 307.5)
    x, last = model.get_initial_state(soc, temperature), rng.uniform(10, 50)
    sqp._is_initialised = False
    b = sqp.solve(x, last)
    costs.append(b)
    iterations.append(b.iterations)
    differences.append((x, last))
ipopt = ChargingController(model, WARM, n_threads=4)
gaps, ipopt_iterations = [], []
for (x, last), b in zip(differences, costs, strict=True):
    ipopt._guess = None
    a = ipopt.solve(x, last)
    assert a.success and b.success
    gaps.append(np.abs(a.inputs - b.inputs).max())
    ipopt_iterations.append(a.iterations)
runs = {"IPOPT": ipopt, "acados SQP": sqp, "acados RTI": rti}
rows, out, histories = [], {}, {}
for name, controller in runs.items():
    ipopt._guess = None
    controller._is_initialised = False
    h = charge_mpc(controller, get_plant())
    histories[name] = h
    ms = 1e3 * h["time"]
    s = summarise(h)
    out[name] = s | {"first": ms[0], "mean": ms[1:].mean(), "p99": np.percentile(ms[1:], 99), "max": ms[1:].max()}
    rows.append(
        [
            name,
            f"{s['time']:.2f}",
            f"{s['temperature']:.2f}",
            *(f"{out[name][k]:.1f}" for k in ("first", "mean", "max")),
        ]
    )
table("solvers", rows)
n = min(len(h["t"]) for h in histories.values())
reference = histories["IPOPT"]["current"][:n]
figure, (a, b) = panels(2, height=2.0)
for name, h in histories.items():
    a.semilogy(h["t"] / 60, 1e3 * h["time"], label=name)
    if name != "IPOPT":
        b.semilogy(
            h["t"][:n] / 60,
            np.maximum(np.abs(h["current"][:n] - reference), 1e-8),
            label=name,
            color="#f47230" if "SQP" in name else "#00b894",
        )
a.set(title="Solve time [ms]", xlabel="Time [min]")
b.set(title="Difference of the current from IPOPT [A m$^{-2}$]", xlabel="Time [min]")
a.legend()
b.legend()
save(figure, "solvers")
qp = {}
for solver in ("FULL_CONDENSING_HPIPM", "PARTIAL_CONDENSING_HPIPM"):
    c = AcadosChargingController(model, WARM, True, BUILD / solver.lower(), qp_solver=solver)
    h = charge_mpc(c, get_plant())
    qp[solver] = [summarise(h)["time"], 1e3 * h["time"][1:].mean(), 1e3 * h["time"][1:].max()]
record(
    "ch21_solvers",
    closed_loop=out,
    gap={"largest": max(gaps), "median": float(np.median(gaps))},
    iterations={"IPOPT": [min(ipopt_iterations), max(ipopt_iterations)], "SQP": [min(iterations), max(iterations)]},
    rti_difference=np.abs(histories["acados RTI"]["current"][:n] - reference).max(),
    qp=qp,
)
