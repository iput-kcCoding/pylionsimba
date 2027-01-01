"""Chapter 7: growth of the SEI film during charging."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import ONE_C, get_values, panels, record, save

FILM = "SEI film growth [m]"


def charge(c_rate, factor=1.0):
    values = get_values(
        0.2,
        **{"SEI reaction exchange current density [A.m-2]": factor * 0.8e-10, "Upper state of charge cut-off": 0.85},
    )
    options = {"SEI": "tafel", "particle": "Fickian diffusion", "MATLAB quirks": "false"}
    return pylionsimba.Simulation(pylionsimba.LIONSIMBA(options, values)).solve(
        4 * 3600, current_density=c_rate * ONE_C, dt=20
    )


figure, (a, b) = panels(2, height=2.1)
results = {}
for c_rate in (0.25, 0.5, 1.0):
    solution = charge(c_rate)
    soc = 100 * solution["State of charge"].entries
    film = solution[FILM].entries
    a.plot(soc, 1e15 * film[0], label=f"{c_rate:g}C")
    lost = np.trapezoid(-(solution["SEI flux [mol.m-2.s-1]"].entries).mean(0), solution.t)
    p = solution.model.param
    lost *= p.n.a * p.n.L * p.F / 3600
    inserted = c_rate * ONE_C * solution.t[-1] / 3600
    results[f"{c_rate:g}C"] = {
        "film_fm": 1e15 * film[:, -1].mean(),
        "lost_Ah_m2": lost,
        "fraction": lost / inserted,
        "ratio_separator_collector": film[0, -1] / film[-1, -1],
        "duration_min": solution.t[-1] / 60,
        "end": solution.termination,
    }
a.set(title="Film growth at the separator [fm]", xlabel="State of charge [%]")
a.legend()
strong = charge(1.0, 1e6)
x = np.arange(0.5, 10) * 8.8
for k, color in ((-1, "#257de0"), (len(strong.t) // 2, "#9cc4f2")):
    b.plot(
        x,
        1e9 * strong[FILM].entries[:, k],
        color=color,
        label=f"SOC {100 * strong['State of charge'].entries[k]:.0f} %",
    )
b.set(title=r"Growth with $10^6$ times $i_{0,s}$ [nm]", xlabel="Distance from the separator [µm]")
b.legend()
save(figure, "sei")
record("ch07_sei", cases=results, strong_film_nm=1e9 * strong[FILM].entries[[0, -1], -1])
