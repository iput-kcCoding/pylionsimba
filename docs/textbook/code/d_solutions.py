"""Numbers of the solutions that need a simulation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pybamm

import pylionsimba
from bookutils import C_E, CORRECTED, ONE_C, PLATING, SOC, VOLTAGE, get_values, mesh, record, rms
from ch11_parameters import names, scale_parameter
from ch20_closed_loop import COLD, WARM, charge_mpc, get_controller, get_plant, summarise


def run(values, rate, t_end=7200, points=15, events=True, **options):
    model = pylionsimba.LIONSIMBA({**CORRECTED, **options}, values, mesh(points))
    return pylionsimba.Simulation(model).solve(t_end, current_density=rate * ONE_C, dt=10, check_events=events)


out = {}
s = run(get_values(0.9), -2, points=20)
out["first3"] = {"end": s.termination, "used": 0.9 - s[SOC].entries[-1], "time": s.t[-1], "c_e": s[C_E].entries[0, -1]}

base = run(get_values(0.2), 2, 900, events=False)
values = get_values(0.2)
out["prm3"] = {
    k: 1e3
    * (
        run(get_values(0.2, **{n: scale_parameter(values[n], 1.1)}), 2, 900, events=False)[VOLTAGE].entries[-1]
        - base[VOLTAGE].entries[-1]
    )
    for k, n in names.items()
}
out["prm3_plating"] = base[PLATING].entries[-1]

porous = {"Positive electrode porosity": 0.45, "Positive electrode active material volume fraction": 0.59 - 0.065}
for name, changes in (("reference", {}), ("porous", porous)):
    s = run(get_values(0.9, **changes), -2, points=20)
    out[f"lim3 {name}"] = {"used": 0.9 - s[SOC].entries[-1], "end": s.termination}

grid, values = np.arange(60.0, 3601, 60.0), get_values(0.8)
inputs = values.copy()
inputs["Current function [A]"] = 0.2 * ONE_C * pylionsimba.CellParameters(values).A_cc
points = {"x_p": 40, "x_s": 40, "x_n": 40, "r_p": 10, "r_n": 10}
traces = []
for model in (pybamm.lithium_ion.DFN(), pybamm.lithium_ion.SPMe()):
    simulation = pybamm.Simulation(model, parameter_values=inputs, var_pts=points)
    traces.append(simulation.solve([0, 3600], t_interp=grid)["Terminal voltage [V]"](grid))
out["pyb3_mV"] = 1e3 * rms(traces[1] - traces[0])

problem = replace(WARM, max_current_density=1.5 * ONE_C, min_plating_potential=0.04)
for points in ((3, 1, 3), (4, 2, 4), (6, 3, 6)):
    controller = get_controller(problem, f"cha4_{points[0]}", points=points, **COLD)
    out[f"cha4 {points}"] = summarise(charge_mpc(controller, get_plant(**COLD), temperature=283.15, t_end=3600))
record("d_solutions", **out)
