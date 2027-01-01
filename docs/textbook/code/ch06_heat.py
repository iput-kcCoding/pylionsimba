"""Chapters 6 and 15: heat sources, energy balance and the sign of the diffusion term."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import CORRECTED, ONE_C, TEMPERATURE, VOLTAGE, get_values, mesh, panels, record, save, table

SOURCES = ("Irreversible electrochemical heating [W.m-3]", "Ohmic heating [W.m-3]", "Reversible heating [W.m-3]")


def solve(points, quirks="false", current=-ONE_C, t_end=600, soc=0.5, **options):
    options = {**CORRECTED, "MATLAB quirks": quirks, **options}
    model = pylionsimba.LIONSIMBA(options, get_values(soc), mesh(points))
    return pylionsimba.Simulation(model, 1e-8, 1e-8).solve(t_end, current_density=current, dt=20, check_events=False)


# snippet: balance
def get_balance(solution):
    """Irreversible heat and electrical loss at the last time [W.m-2]."""
    model = solution.model
    last = lambda name: solution[name].entries[..., -1]
    heat = model.widths @ (last(SOURCES[0]) + last(SOURCES[1]))
    flux, stored = last("Intercalation flux [mol.m-2.s-1]"), 0.0
    for k, electrode in (("positive", model.param.p), ("negative", model.param.n)):
        U = last(f"{k.capitalize()} electrode open-circuit potential [V]")
        stored += electrode.a * model.dx[k] * flux[model.electrode_slices[k]] @ U
    loss = last("Current density [A.m-2]") * last("Voltage [V]") - model.param.F * stored
    return heat, loss


# snippet: end


counts = (10, 20, 40, 80)
ratio = {q: [np.divide(*get_balance(solve(n, q))) for n in counts] for q in ("false", "true")}
table(
    "heat_ratio",
    [[str(n), f"{100 * (ratio['false'][i] - 1):+.1f}\\,\\%", f"{ratio['true'][i]:.2f}"] for i, n in enumerate(counts)],
)

right, wrong = solve(40, t_end=2400, soc=0.85), solve(40, "true", t_end=2400, soc=0.85)
lumped = solve(40, t_end=2400, soc=0.85, thermal="lumped with entropic heat")
figure, (a, b, c) = panels(3, columns=3)
minutes = right.t / 60
for name, label in zip(SOURCES, ("reaction", "ohmic", "reversible"), strict=True):
    a.plot(minutes, right.model.widths @ right[name].entries, label=label)
a.set(title="Heat per area [W m$^{-2}$]", xlabel="Time [min]")
a.legend()
b.plot(minutes, right[TEMPERATURE].entries.mean(0) - 273.15, label="corrected")
b.plot(minutes, wrong[TEMPERATURE].entries.mean(0) - 273.15, ls="--", label="original sign")
b.set(title="Mean temperature [°C]", xlabel="Time [min]")
b.legend()
for q, label, style in (("false", "corrected", "-o"), ("true", "original sign", "--s")):
    c.semilogx(counts, ratio[q], style, ms=4, label=label)
c.axhline(1, color="#6b7780", ls=":")
c.set(title="Irreversible heat / loss", xlabel="Nodes per layer", ylim=(0, 3.2))
c.set_xticks(counts, counts)
c.minorticks_off()
c.legend(loc="center right")
save(figure, "heat")
spread = np.ptp(right[TEMPERATURE].entries, axis=0)
record(
    "ch06_heat",
    ratio=ratio,
    rise_corrected=right[TEMPERATURE].entries.mean(0)[[30, -1]] - 298.15,
    rise_original=wrong[TEMPERATURE].entries.mean(0)[[30, -1]] - 298.15,
    rise_lumped=lumped[TEMPERATURE].entries.mean(0)[[30, -1]] - 298.15,
    largest_temperature_difference_in_cell=spread.max(),
    heat_at_20min={n: right.model.widths @ right[n].entries[:, 60] for n in SOURCES},
    voltage_difference=1e3 * np.abs(right[VOLTAGE].entries - wrong[VOLTAGE].entries).max(),
)
areal = {}
p = right.model.param
layers = (
    (p.p.L_cc, p.p.rho_c_p_cc),
    (p.p.L, p.p.rho_c_p),
    (p.s.L, p.s.rho_c_p),
    (p.n.L, p.n.rho_c_p),
    (p.n.L_cc, p.n.rho_c_p_cc),
)
record(
    "ch06_numbers",
    areal_heat_capacity=sum(L * c for L, c in layers),
    lumped_heat_capacity=p.heat_capacity,
    lumped_per_area=p.heat_capacity / p.A_cc,
    cooling_lumped_per_area=p.h_total * p.A_cooling / p.A_cc,
    area=p.A_cc,
    cooling_area=p.A_cooling,
    biot=1.0 * 193e-6 / 2 / 1.0,
    time_constant_lumped=p.heat_capacity / p.h_total / p.A_cooling,
)
