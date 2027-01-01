"""Chapter 3: transport properties and the steady state of the electrolyte."""

from __future__ import annotations

import casadi
import numpy as np

import pylionsimba
from bookutils import C_E, ONE_C, get_values, mesh, panels, positions, record, rms, save
from pylionsimba.parameters import CellParameters

param = CellParameters(get_values())
isothermal = CellParameters(get_values(name="Torchio2016_isothermal"))


def bulk(function, domain, c_e, T):
    """Property without the factor of the porous structure."""
    value = getattr(domain, function)(casadi.DM(c_e), T)
    return np.asarray(casadi.DM(value)).ravel() / domain.transport_efficiency


c_e = np.linspace(50, 3000, 200)
figure, (a, b, c) = panels(3, columns=3, height=1.9)
for T, color in ((273.15, "#257de0"), (298.15, "#00b894"), (323.15, "#f47230")):
    label = f"{T - 273.15:.0f} °C"
    a.plot(c_e / 1e3, 1e10 * bulk("D_e", param.s, c_e, T), color=color, label=label)
    b.plot(c_e / 1e3, bulk("kappa_e", param.s, c_e, T), color=color)
b.plot(c_e / 1e3, bulk("kappa_e", isothermal.s, c_e, 298.15), color="#6b7780", ls="--", label="isothermal mode")
a.set(title=r"Diffusivity [$10^{-10}$ m$^2$ s$^{-1}$]", xlabel="Concentration [mol L$^{-1}$]")
b.set(title="Conductivity [S m$^{-1}$]", xlabel="Concentration [mol L$^{-1}$]")
a.legend()
b.legend()


def steady_profile(x, current_density, param):
    """Steady electrolyte concentration for uniform reactions and a constant diffusivity."""
    lengths = param.p.L, param.s.L, param.n.L
    D_p, D_s, D_n = (float(d.D_e(1000.0, 298.15)) for d in (param.p, param.s, param.n))
    g = (1 - param.t_plus) * current_density / param.F
    L_p, L_s, L_n = lengths
    # Shape relative to the interface between positive electrode and separator
    left = lambda s: g * (L_p**2 - s**2) / (2 * L_p * D_p)
    middle = lambda s: -g * (s - L_p) / D_s
    y = lambda s: L_p + L_s + L_n - s
    right = lambda s: -g * L_s / D_s - g * (L_n**2 - y(s) ** 2) / (2 * L_n * D_n)
    shape = np.where(x < L_p, left(x), np.where(x < L_p + L_s, middle(x), right(x)))
    stored = (
        param.p.epsilon * g * L_p**2 / (3 * D_p)
        - param.s.epsilon * g * L_s**2 / (2 * D_s)
        - param.n.epsilon * L_n * (g * L_s / D_s + g * L_n / (3 * D_n))
    )
    volume = param.p.epsilon * L_p + param.s.epsilon * L_s + param.n.epsilon * L_n
    return param.c_e_init - stored / volume + shape


model = pylionsimba.LIONSIMBA({"thermal": "isothermal"}, get_values(0.5, "Torchio2016_isothermal"), mesh(40))
current = -0.5 * ONE_C
solution = pylionsimba.Simulation(model).solve(1800, current_density=current, dt=10)
x = positions(model)
exact = steady_profile(1e-6 * x, current, model.param)
for seconds, color in ((60, "#9cc4f2"), (300, "#5a9fe8"), (1800, "#257de0")):
    c.plot(x, solution[C_E].entries[:, seconds // 10], color=color, label=f"{seconds} s")
c.plot(x, exact, color="#f47230", ls="--")
c.lines[-1].set_label("steady state")
c.set(title="$c_e$ at C/2 [mol m$^{-3}$]", xlabel="Position [µm]")
c.legend()
save(figure, "electrolyte")
final = solution[C_E].entries[:, -1]
porosity = np.repeat([0.385, 0.724, 0.485], 40)
amount = porosity * model.widths @ solution[C_E].entries
record(
    "ch03_electrolyte",
    rms_difference=rms(final - exact),
    span_model=np.ptp(final),
    span_exact=np.ptp(exact),
    salt_conservation=np.ptp(amount) / amount[0],
    kappa_ratio=bulk("kappa_e", param.s, [1000.0], 298.15) / bulk("kappa_e", isothermal.s, [1000.0], 298.15),
    kappa_1000=bulk("kappa_e", param.s, [1000.0], 298.15),
    D_1000=bulk("D_e", param.s, [1000.0], 298.15),
    limiting_current_density=ONE_C / 2 * 1000 / (1000 - exact.min()),
)
