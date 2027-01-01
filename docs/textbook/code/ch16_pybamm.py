"""Chapter 16: the same cell in pylionsimba and PyBaMM."""

from __future__ import annotations

import time

import numpy as np
import pybamm

import pylionsimba
from bookutils import C_E, CORRECTED, VOLTAGE, get_values, mesh, panels, positions, record, rms, save, table

values, T_END = get_values(0.8), 1800
grid = np.arange(60.0, T_END + 1, 60.0)
counts = (10, 20, 40, 80)


# snippet: both
def solve_lionsimba(points, options=CORRECTED, thermal="isothermal"):
    model = pylionsimba.LIONSIMBA({**options, "thermal": thermal}, values, mesh(points))
    simulation = pylionsimba.Simulation(model, 1e-7, 1e-7)
    return simulation.solve(T_END, current_density=-29.23, dt=60, check_events=False), simulation


def solve_pybamm(points, model=None):
    inputs = values.copy()
    inputs["Current function [A]"] = 29.23 * pylionsimba.CellParameters(values).A_cc
    points = {"x_p": points, "x_s": points, "x_n": points, "r_p": 6, "r_n": 6}
    simulation = pybamm.Simulation(
        model or pybamm.lithium_ion.DFN(),
        parameter_values=inputs,
        var_pts=points,
        solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-7),
    )
    return simulation.solve([0, T_END], t_interp=grid), simulation


# snippet: end


ours = {n: solve_lionsimba(n)[0][VOLTAGE](grid) for n in counts}
theirs = {n: solve_pybamm(n)[0]["Terminal voltage [V]"](grid) for n in counts}


# Each code is extrapolated with its own order of convergence
def extrapolate(v):
    p = np.log2(rms(v[40] - v[20]) / rms(v[80] - v[40]))
    return v[80] + (v[80] - v[40]) / (2**p - 1), p


limit, order = extrapolate(ours)
limit_pybamm, order_pybamm = extrapolate(theirs)
rows = [
    [
        str(n),
        f"{1e3 * rms(ours[n] - limit):.2f}",
        f"{1e3 * rms(theirs[n] - limit):.2f}",
        f"{1e3 * rms(ours[n] - theirs[n]):.2f}",
    ]
    for n in counts
]
table("mesh_codes", rows)

speed = []
reference = limit


def measure(label, build, get):
    clock = time.perf_counter()
    solution, simulation = build()
    first = time.perf_counter() - clock
    repeats = []
    for _ in range(5):
        clock = time.perf_counter()
        if isinstance(simulation, pybamm.Simulation):
            simulation.solve([0, T_END], t_interp=grid)
        else:
            simulation.solve(T_END, current_density=-29.23, dt=60, check_events=False)
        repeats.append(time.perf_counter() - clock)
    speed.append(
        [label, f"{1e3 * rms(get(solution) - reference):.2f}", f"{first:.2f}", f"{1e3 * np.median(repeats):.0f}"]
    )


lion = lambda s: s[VOLTAGE](grid)
pyb = lambda s: s["Terminal voltage [V]"](grid)
quartic = {**CORRECTED, "particle": "quartic profile", "particle mesh": "uniform"}
measure("pylionsimba, Chebyshev particles", lambda: solve_lionsimba(20), lion)
measure("pylionsimba, quartic particles", lambda: solve_lionsimba(20, quartic), lion)
measure("PyBaMM DFN", lambda: solve_pybamm(20), pyb)
measure("PyBaMM SPMe", lambda: solve_pybamm(20, pybamm.lithium_ion.SPMe()), pyb)
measure("PyBaMM SPM", lambda: solve_pybamm(20, pybamm.lithium_ion.SPM()), pyb)
table("speed", speed)

fine, _ = solve_lionsimba(40)
dfn, _ = solve_pybamm(40)
figure, (a, b) = panels(2, height=2.1)
a.plot(grid / 60, lion(fine), label="pylionsimba")
a.plot(grid / 60, pyb(dfn), ls="--", label="PyBaMM")
a.set(title="Terminal voltage [V]", xlabel="Time [min]")
a.legend()
x = positions(fine.model)
for k, color in ((2, "#9cc4f2"), (30, "#257de0")):
    b.plot(x, fine[C_E].entries[:, k], color=color, label=f"{k} min")
    # PyBaMM counts from the negative collector
    b.plot(
        x, dfn["Electrolyte concentration [mol.m-3]"](t=60.0 * k, x=(193 - x) * 1e-6), color="#f47230", ls="--", lw=1
    )
b.set(title="$c_e$ [mol m$^{-3}$], dashed: PyBaMM", xlabel="Distance from the positive collector [µm]")
b.legend()
save(figure, "codes")
record(
    "ch16_pybamm",
    order=order,
    order_pybamm=order_pybamm,
    limit_difference_mV=1e3 * rms(limit - limit_pybamm),
    rows=rows,
    speed=speed,
)
