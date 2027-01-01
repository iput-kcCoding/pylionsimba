"""Chapters 19 and 20: one optimal control problem, and charging in closed loop."""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

import pylionsimba
from bookutils import ONE_C, panels, record, save, table
from closed_loop import WARM, cc_cv, charge, charge_mpc, get_controller, get_plant, summarise, tune_cc_cv
from pylionsimba.control import ChargingController

COLD = {"Initial temperature [K]": 283.15, "Ambient temperature [K]": 283.15}
COOLING = "Total heat transfer coefficient [W.m-2.K-1]"


def temperature_law(problem, max_voltage=4.2, gain=15.0, reset=200.0, start=35.0, dt=20.0):
    """Largest current that a proportional-integral temperature loop and a voltage loop allow."""
    memory = {"integral": start, "voltage": problem.max_current_density}

    # snippet: simple
    def law(state, voltage, temperature, current):
        error = problem.max_temperature - 0.1 - temperature
        by_temperature = gain * error + memory["integral"]
        by_voltage = memory["voltage"] + 100.0 * (max_voltage - voltage)
        value = np.clip(min(by_temperature, by_voltage), 0, problem.max_current_density)
        if value == by_temperature:
            integral = memory["integral"] + gain * error * dt / reset
            memory["integral"] = np.clip(integral, 0, problem.max_current_density)
        memory["voltage"] = value
        return value, 0.0, True

    # snippet: end

    return law


def draw(cases, name, problem):
    figure, axes = panels(4)
    keys = ("current", "temperature", "voltage", "plating")
    for (label, h), color in zip(cases.items(), ("#257de0", "#f47230", "#00b894", "#f2a600"), strict=False):
        stop = h["soc"] <= 0.8
        t = h["t"][stop] / 60
        for axis, key in zip(axes, keys, strict=True):
            y = h[key][stop]
            y = y - 273.15 if key == "temperature" else 1e3 * y if key == "plating" else y
            if key == "current":
                axis.step(t, y, where="pre", color=color, label=label)
            else:
                axis.plot(t, y, color=color)
    limits = (problem.max_current_density, problem.max_temperature - 273.15, 4.2, 1e3 * problem.min_plating_potential)
    for axis, title, limit in zip(
        axes,
        ("Current density [A m$^{-2}$]", "Temperature [°C]", "Voltage [V]", "Plating potential [mV]"),
        limits,
        strict=True,
    ):
        axis.set_title(title)
        axis.axhline(limit, color="#6b7780", ls=":", lw=1)
    axes[0].legend()
    for axis in axes[2:]:
        axis.set_xlabel("Time [min]")
    save(figure, name)


def line(s):
    time = "not reached" if np.isnan(s["time"]) else f"{s['time']:.1f}"
    return [time, f"{s['voltage']:.3f}", f"{s['temperature']:.1f}", f"{s['plating']:.0f}"]


def single():
    model = pylionsimba.ReducedModel()
    # One optimal control problem, solved to convergence
    # snippet: single
    ipopt = ChargingController(model, WARM)
    plans = {}
    for soc, temperature in ((0.2, 298.15), (0.5, 307.0), (0.72, 308.0)):
        result = ipopt.solve(model.get_initial_state(soc, temperature), previous_current_density=30.0)
        plans[soc] = result
    # snippet: end
    figure, axes = panels(3, columns=3, height=1.8)
    info = {}
    for (soc, r), color in zip(plans.items(), ("#257de0", "#f47230", "#00b894"), strict=True):
        t = np.arange(16) * WARM.dt
        y = np.array(
            [
                np.asarray(model.output_function(x, u)).ravel()
                for x, u in zip(r.states, np.r_[r.inputs, r.inputs[-1]], strict=True)
            ]
        )
        axes[0].step(t, np.r_[r.inputs, r.inputs[-1]], where="post", color=color, label=f"from {soc:.0%}")
        axes[1].plot(t, y[:, 2] - 273.15, color=color)
        axes[2].plot(t, 100 * y[:, 1], color=color)
        info[soc] = {
            "iterations": r.iterations,
            "inputs": r.inputs,
            "max_T": y[:, 2].max() - 273.15,
            "time_ms": 1e3 * r.solve_time,
        }
    for axis, title in zip(
        axes, ("Current density [A m$^{-2}$]", "Temperature [°C]", "State of charge [%]"), strict=True
    ):
        axis.set_title(title)
        axis.set_xlabel("Time in the horizon [s]")
    axes[1].axhline(35, color="#6b7780", ls=":")
    axes[0].legend()
    save(figure, "plans")
    record(
        "ch19_single", plans=info, variables=int(ipopt._bounds["lbx"].size), constraints=int(ipopt._bounds["lbg"].size)
    )


def warm():
    out = {}
    mpc = charge_mpc(get_controller(WARM, "nominal"), get_plant())
    tuned = tune_cc_cv(get_plant, WARM)
    simple = charge(temperature_law(WARM), get_plant())
    draw({"NMPC": mpc, "tuned CC-CV": tuned[3], "temperature loop": simple}, "warm", WARM)
    out["warm"] = {"NMPC": summarise(mpc), "CC-CV": summarise(tuned[3], 0.7999), "temperature loop": summarise(simple)}
    out["tuned"] = {"current": tuned[1], "c_rate": tuned[1] / ONE_C, "voltage": tuned[2]}
    out["estimate_error"] = {
        "end": mpc["estimate"][-1] - mpc["soc"][-1],
        "largest_after_200s": np.abs(mpc["estimate"] - mpc["soc"])[10:].max(),
    }
    table("warm", [[name, *line(s)] for name, s in out["warm"].items()])

    record("ch20_warm", **out)


def faults():
    controller, out = get_controller(WARM, "faults"), {}
    tuned = tune_cc_cv(get_plant, WARM)
    # The plant differs from the model, and no controller is tuned again
    rows = []
    faults = {
        "none": {},
        r"cooling $-30\,\%$": {COOLING: 0.7},
        r"cooling $+30\,\%$": {COOLING: 1.3},
        r"negative diffusivity $-50\,\%$": {"diffusivity": 0.5},
        r"ambient $+5$\,K": {"Ambient temperature [K]": 303.15},
    }
    nominal_cooling = get_plant().model.param.h_total
    for name, fault in faults.items():
        fault = dict(fault)
        if COOLING in fault:
            fault[COOLING] *= nominal_cooling
        h = charge_mpc(controller, get_plant(**fault))
        controller._is_initialised = False
        limits = {"Upper voltage cut-off [V]": tuned[2], "Upper state of charge cut-off": 0.8}
        c = cc_cv(get_plant(**fault, **limits), tuned[1], tuned[2])
        p = charge(temperature_law(WARM), get_plant(**fault))
        out[name] = {"NMPC": summarise(h), "CC-CV": summarise(c, 0.7999), "temperature loop": summarise(p)}
        rows += [[name if k == "NMPC" else "", k, *line(s)] for k, s in out[name].items()]
    table("faults", rows)
    record("ch20_faults", **out)


def horizon():
    out = {}
    # Horizon and sample time
    rows = []
    for dt, horizon in ((20, 3), (20, 8), (20, 15), (20, 30), (10, 30), (40, 8)):
        problem = replace(WARM, dt=float(dt), horizon=horizon)
        c = get_controller(problem, f"n{dt}_{horizon}")
        h = charge_mpc(c, get_plant())
        s = summarise(h)
        out[f"dt {dt}, N {horizon}"] = s | {"ms": 1e3 * h["time"].mean()}
        rows.append([str(dt), str(horizon), *line(s), f"{1e3 * h['time'][1:].mean():.1f}"])
    table("horizon", rows)
    record("ch20_horizon", **out)


def cold():
    out = {}
    # Cold cell: the plating potential is the limit that matters
    rows = []
    for points in ((3, 1, 3), (4, 2, 4), (6, 3, 6)):
        c = get_controller(WARM, f"cold{points[0]}", points=points, **COLD)
        h = charge_mpc(c, get_plant(**COLD), temperature=283.15, t_end=3600)
        s = summarise(h)
        error = h["estimate"] - h["soc"]
        out[str(points)] = s | {
            "ms": 1e3 * h["time"].mean(),
            "substeps": c.model.get_substeps(20.0),
            "estimate": error[np.argmax(np.abs(error[10:])) + 10],
        }
        rows.append(
            [
                "+".join(map(str, points)),
                *line(s),
                f"{100 * out[str(points)]['estimate']:+.1f}",
                str(s["failed"]),
                f"{out[str(points)]['ms']:.0f}",
            ]
        )
        if points == (4, 2, 4):
            mpc = h
    table("cold_grid", rows)
    tuned = tune_cc_cv(lambda **c: get_plant(**COLD, **c), WARM)
    simple = charge(temperature_law(WARM), get_plant(**COLD))
    draw({"NMPC": mpc, "tuned CC-CV": tuned[3], "temperature loop": simple}, "cold", WARM)
    cases = {"NMPC": summarise(mpc), "CC-CV": summarise(tuned[3], 0.7999), "temperature loop": summarise(simple)}
    out |= cases | {"tuned": {"current": tuned[1], "c_rate": tuned[1] / ONE_C, "voltage": tuned[2]}}
    table("cold", [[name, *line(s)] for name, s in cases.items()])
    record("ch20_cold", **out)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("single", "warm", "faults", "horizon", "cold"):
        globals()[name]()
