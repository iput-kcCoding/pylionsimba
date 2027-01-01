"""Chapter 11: table of the parameters and the sensitivity of a discharge to them."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import CORRECTED, ONE_C, SOC, VOLTAGE, get_values, mesh, panels, record, save, table
from pylionsimba.parameters import CellParameters

values = get_values(0.9)
p = CellParameters(values)
rows = []
for name, symbol, scale, unit, digits in (
    ("L", r"$L$", 1e6, r"$\mu$m", 1),
    ("epsilon", r"$\epse$", 1, "--", 3),
    ("epsilon_s", r"$\epss$", 1, "--", 3),
    ("transport_efficiency", r"$\epse^{\beta}$", 1, "--", 3),
    ("R", r"$R$", 1e6, r"$\mu$m", 1),
    ("a", r"$a$", 1e-3, r"$10^3$\,m$^{-1}$", 0),
    ("c_max", r"$\cmax$", 1, "mol\\,m$^{-3}$", 0),
    ("sigma_eff", r"$\sigma^{\mathrm{eff}}$", 1, "S\\,m$^{-1}$", 2),
):
    cells = [f"{scale * float(getattr(d, name)):,.{digits}f}" if hasattr(d, name) else "--" for d in (p.p, p.s, p.n)]
    rows.append([symbol, *(c.replace(",", r"\,") for c in cells), unit])
table("parameters", rows)
# Response of the discharge to a change of one parameter by ten percent
# snippet: sensitivity
names = {
    "positive electrode thickness": "Positive electrode thickness [m]",
    "negative particle radius": "Negative particle radius [m]",
    "positive particle radius": "Positive particle radius [m]",
    "electrolyte conductivity": "Electrolyte conductivity [S.m-1]",
    "electrolyte diffusivity": "Electrolyte diffusivity [m2.s-1]",
    "separator thickness": "Separator thickness [m]",
}


def scale_parameter(value, factor):
    """Multiply a number or a function by a factor."""
    if callable(value):
        return lambda *arguments: factor * value(*arguments)
    return factor * value


def discharge(**changes):
    model = pylionsimba.LIONSIMBA(CORRECTED, get_values(0.9, **changes), mesh(15))
    return pylionsimba.Simulation(model).solve(1800, current_density=-ONE_C, dt=20, check_events=False)


reference = discharge()
changes = {label: discharge(**{key: scale_parameter(values[key], 1.1)}) for label, key in names.items()}
# snippet: end
out = {k: 1e3 * (s[VOLTAGE].entries[-1] - reference[VOLTAGE].entries[-1]) for k, s in changes.items()}
figure, (axis,) = panels(1, columns=1, height=1.9)
order = sorted(out, key=lambda k: abs(out[k]))
axis.barh(order, [out[k] for k in order], height=0.55)
axis.axvline(0, color="#6b7780", lw=0.8)
axis.set_title("Change of the voltage after 30 min at 1C for +10 % [mV]")
axis.grid(axis="y", visible=False)
save(figure, "sensitivity")
record(
    "ch11_parameters",
    change_mV=out,
    soc=reference[SOC].entries[-1],
    stoichiometry=[float(x) for x in (p.x_0, p.x_100, p.y_0, p.y_100)],
    keys=[k for k in values if "xponent" in k or "Bruggeman" in k][:12],
    capacity=ONE_C * 1.0,
    heat=[float(p.heat_capacity), float(p.h_total)],
    attributes=[a for a in vars(p.p) if not a.startswith("_")],
    capacity_ratio=float(p.p.c_max * p.p.epsilon_s * p.p.L / (p.n.c_max * p.n.epsilon_s * p.n.L)),
    check=np.isfinite(list(out.values())).all(),
)
