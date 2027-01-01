"""Chapters 12 to 14: operating a cell and a pack. The cases follow the examples of LIONSIMBA."""

from __future__ import annotations

import sys

import casadi
import numpy as np

import pylionsimba
from bookutils import ONE_C, ORANGE, SOC, TEMPERATURE, VOLTAGE, get_values, mesh, panels, record, save, table

CURRENT = "Current density [A.m-2]"
OPTIONS = {"particle": "Fickian diffusion", "MATLAB quirks": "false"}


def draw(cases, name, limits=None):
    """Voltage, current, temperature and state of charge of several solutions."""
    figure, axes = panels(4)
    for label, s in cases.items():
        t = s.t / 60
        for axis, values in zip(
            axes,
            (s[VOLTAGE].entries, s[CURRENT].entries, s[TEMPERATURE].entries[-1] - 273.15, 100 * s[SOC].entries),
            strict=True,
        ):
            axis.plot(t, values, label=label)
    for axis, title in zip(
        axes, ("Voltage [V]", "Current density [A m$^{-2}$]", "Temperature [°C]", "State of charge [%]"), strict=True
    ):
        axis.set_title(title)
    for index, value in (limits or {}).items():
        axes[index].axhline(value, color=ORANGE, ls=":")
    for axis in axes[2:]:
        axis.set_xlabel("Time [min]")
    if len(cases) > 1:
        axes[0].legend()
    save(figure, name)


def cell(soc, points=10, **changes):
    return pylionsimba.Simulation(pylionsimba.LIONSIMBA(OPTIONS, get_values(soc, **changes), mesh(points)))


def profiles():
    # snippet: profiles
    steps = pylionsimba.PiecewiseConstant(
        durations=[50, 10, 150, 200, 5, 200, 10],
        values=[-29.5, 14.75, -14.75, -29.5, -58.0, -29.5, 14.75],
    )
    simulation = cell(0.85, points=30)
    drive = simulation.solve(625, current_density=steps)
    sine = simulation.solve(625, current_density=lambda t, V: 30 * casadi.sin(t / 100))
    # snippet: end
    draw({"steps": drive, "sine": sine}, "profiles")
    record(
        "ch12_profiles",
        points=len(drive.t),
        largest_sag=drive[VOLTAGE].entries.min(),
        final_soc=[drive[SOC].entries[-1], sine[SOC].entries[-1]],
        solve=[drive.solve_time, sine.solve_time],
    )


def cccv():
    # snippet: cccv
    charge = cell(0.2, **{"Upper voltage cut-off [V]": 4.1, "Upper state of charge cut-off": 1.0})
    hold = cell(0.2, **{"Upper state of charge cut-off": 1.0})
    first = charge.solve(7200, current_density=1.0 * 29.23, dt=5)
    second = hold.solve(5400, voltage=first["Voltage [V]"].entries[-1], initial_state=first.last_state, dt=5)
    solution = first + second
    # snippet: end
    draw({"": solution}, "cccv", {0: 4.1})
    i = solution[CURRENT].entries
    k = np.argmax((solution.t > first.t[-1] + 10) & (i < ONE_C / 20))
    record(
        "ch12_cccv",
        end_cc=first.t[-1] / 60,
        soc_cc=first[SOC].entries[-1],
        reason=first.termination,
        time_c20=solution.t[k] / 60 if k else None,
        soc_end=solution[SOC].entries[-1],
        i_end=i[-1],
        charge_balance=(np.trapezoid(i, solution.t) / 3600, solution[SOC].entries[-1] - 0.2),
        rise=solution[TEMPERATURE].entries.max() - 298.15,
    )


def power():
    # snippet: power
    simulation = cell(0.2)
    charge = simulation.solve(5e4, power_density=120.0, dt=10)
    discharge = cell(0.8).solve(5e4, power_density=-120.0, dt=10)
    # snippet: end
    draw({"charge": charge, "discharge": discharge}, "power")
    record(
        "ch12_power",
        ends=[charge.termination, discharge.termination],
        minutes=[charge.t[-1] / 60, discharge.t[-1] / 60],
        currents=[charge[CURRENT].entries[[1, -1]], discharge[CURRENT].entries[[1, -1]]],
        error=np.abs(charge[CURRENT].entries * charge[VOLTAGE].entries - 120)[1:].max(),
    )


def feedback():
    # snippet: feedback
    gains = (20.0, 100.0, 1000.0)
    simulation = cell(0.2, **{"Upper state of charge cut-off": 1.0})
    cases = {
        f"K = {gain:g}": simulation.solve(5400, current_density=lambda t, V, gain=gain: gain * (4.15 - V), dt=10)
        for gain in gains
    }
    # snippet: end
    draw(cases, "feedback", {0: 4.15})
    record(
        "ch12_feedback",
        offset_mV={k: 1e3 * (4.15 - s[VOLTAGE].entries[-1]) for k, s in cases.items()},
        peak={k: s[CURRENT].entries.max() for k, s in cases.items()},
        soc={k: s[SOC].entries[-1] for k, s in cases.items()},
        end={k: (s.termination, s.t[-1] / 60) for k, s in cases.items()},
    )


def rates():
    figure, (a, b) = panels(2, height=2.1)
    rows = []
    shades = ("#9cc4f2", "#5a9be8", "#257de0", "#1a559b", "#0e2f58")
    for rate, shade in zip((0.2, 0.5, 1.0, 1.5, 2.0), shades, strict=True):
        s = cell(0.9, points=20).solve(3600 / rate, current_density=-rate * ONE_C, dt=max(1.0, 5 / rate))
        used = 100 * (0.9 - s[SOC].entries)
        a.plot(used, s[VOLTAGE].entries, label=f"{rate:g}C", color=shade)
        b.plot(used, s["Electrolyte concentration [mol.m-3]"].entries[0], color=shade)
        energy = np.trapezoid(-s[CURRENT].entries * s[VOLTAGE].entries, s.t) / 3600
        rows.append(
            [
                f"{rate:g}C",
                f"{used[-1]:.1f}",
                f"{energy:.1f}",
                f"{s[TEMPERATURE].entries.max() - 298.15:.1f}",
                f"{s['Electrolyte concentration [mol.m-3]'].entries.min():.0f}",
                s.termination.split(" [")[0].lower(),
            ]
        )
    a.set(title="Voltage [V]", xlabel="Discharged part of the capacity [%]")
    b.set(title="$c_e$ at the positive collector [mol m$^{-3}$]", xlabel="Discharged part of the capacity [%]")
    a.legend(ncols=2)
    save(figure, "rates")
    table("rates", rows)


def cooling():
    cases, name = {}, "current collector surface heat transfer coefficient [W.m-2.K-1]"
    for h in (0.01, 1.0, 100.0):
        cases[h] = cell(0.85, **{f"{k} {name}": h for k in ("Negative", "Positive")}).solve(
            3600, current_density=-ONE_C, dt=10
        )
    figure, (a, b) = panels(2, height=2.0)
    for h, s in cases.items():
        a.plot(s.t / 60, s[TEMPERATURE].entries[-1] - 273.15, label=f"$h$ = {h:g} W m$^{{-2}}$ K$^{{-1}}$")
        b.plot(s.t / 60, s[VOLTAGE].entries)
    a.set(title="Temperature [°C]", xlabel="Time [min]")
    b.set(title="Voltage [V]", xlabel="Time [min]")
    a.legend()
    save(figure, "cooling")
    record(
        "ch13_cooling",
        rise={h: s[TEMPERATURE].entries.max() - 298.15 for h, s in cases.items()},
        voltage_30min={h: s[VOLTAGE](1800.0) for h, s in cases.items()},
        inner_gradient={h: np.ptp(s[TEMPERATURE].entries, axis=0).max() for h, s in cases.items()},
    )


def pack():
    # snippet: pack
    strong, weak = get_values(0.85), get_values(0.85)
    weak["Initial concentration in negative electrode [mol.m-3]"] *= 0.9
    thick = get_values(0.85)
    thick["Positive electrode thickness [m]"] *= 1.5
    cells = [pylionsimba.LIONSIMBA(OPTIONS, v, mesh(10)) for v in (strong, weak, thick)]
    simulation = pylionsimba.Simulation(pylionsimba.SeriesPack(cells))
    solution = simulation.solve(3600, current_density=-29.23, dt=10)
    # snippet: end
    figure, (a, b) = panels(2, height=2.1)
    names = ("reference", "10 % less lithium", "thicker positive electrode")
    for k, name in enumerate(names, 1):
        a.plot(solution.t / 60, solution[f"Cell {k} voltage [V]"].entries, label=name)
        b.plot(solution.t / 60, solution[f"Cell {k} cell temperature [K]"].entries[5] - 273.15)
    a.set(title="Cell voltage [V]", xlabel="Time [min]")
    b.set(title="Cell temperature [°C]", xlabel="Time [min]")
    a.legend()
    save(figure, "pack")
    record(
        "ch14_pack",
        end=solution.termination,
        minutes=solution.t[-1] / 60,
        pack_voltage=solution[VOLTAGE].entries[[0, -1]],
        soc=[solution[f"Cell {k} state of charge"].entries[-1] for k in (1, 2, 3)],
        cell_voltage=[solution[f"Cell {k} voltage [V]"].entries[-1] for k in (1, 2, 3)],
        solve=solution.solve_time,
        states=[simulation.model.x.shape[0], simulation.model.z.shape[0]],
        temperature=[solution[f"Cell {k} cell temperature [K]"].entries[5, -1] - 298.15 for k in (1, 2, 3)],
    )


if __name__ == "__main__":
    for task in sys.argv[1:] or ("profiles", "cccv", "power", "feedback", "rates", "cooling", "pack"):
        globals()[task]()
