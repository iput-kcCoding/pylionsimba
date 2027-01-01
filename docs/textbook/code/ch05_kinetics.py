"""Chapter 5: potentials, exchange current and the parts of the cell voltage."""

from __future__ import annotations

import casadi
import numpy as np

import pylionsimba
from bookutils import CORRECTED, ONE_C, PHI_E, VOLTAGE, get_values, mesh, panels, record, save
from pylionsimba.parameters import CellParameters

param = CellParameters(get_values())


def evaluate(function, *arguments):
    return np.asarray(casadi.DM(function(*map(casadi.DM, arguments)))).ravel()


figure, (a, b, c, d) = panels(4)
sto = np.linspace(0.01, 0.995, 400)
sto_p = sto[sto > 0.48]
a.plot(sto_p, evaluate(param.p.U, sto_p, 298.15), label="LiCoO$_2$")
a2 = sto[sto < 0.9]
a.plot(a2, evaluate(param.n.U, a2, 298.15), label="graphite")
for low, high, color, level in ((param.y_100, param.y_0, "#257de0", 3.3), (param.x_0, param.x_100, "#f47230", 0.9)):
    a.annotate("", (low, level), (high, level), arrowprops={"arrowstyle": "<->", "color": color})
a.set(title="Open-circuit potential [V]", xlabel="Stoichiometry", ylim=(0, 4.6))
a.legend(loc="center left")
soc = np.linspace(0.005, 1, 300)
x, y = param.get_stoichiometries(soc)
b.plot(100 * soc, evaluate(param.p.U, y, 298.15) - evaluate(param.n.U, x, 298.15))
b.set(title="Open-circuit voltage of the cell [V]", xlabel="State of charge [%]")
c.plot(sto_p, 1e3 * evaluate(param.p.dUdT, sto_p), label="LiCoO$_2$")
c.plot(a2, 1e3 * evaluate(param.n.dUdT, a2), label="graphite")
c.set(title=r"Entropic coefficient [mV K$^{-1}$]", xlabel="Stoichiometry")
for electrode, grid in ((param.p, sto_p), (param.n, a2)):
    d.plot(grid, evaluate(electrode.j0, np.full(grid.size, 1000.0), grid * electrode.c_max, 298.15))
d.set(title=r"Exchange-current density [A m$^{-2}$]", xlabel="Surface stoichiometry")
save(figure, "thermodynamics")

model = pylionsimba.LIONSIMBA(
    {**CORRECTED, "edge values": "centroid", "thermal": "isothermal"}, get_values(0.9), mesh(40)
)
solution = pylionsimba.Simulation(model).solve(3200, current_density=-ONE_C, dt=10, check_events=False)
eta = solution["Reaction overpotential [V]"].entries
surface = solution["Particle surface concentration [mol.m-3]"].entries
phi_e = solution[PHI_E].entries
c_s = solution["Particle concentration [mol.m-3]"].entries
from pylionsimba.spatial_methods import get_spherical_average_weights

weights = get_spherical_average_weights(12, "Chebyshev")
mean_n = np.array([weights @ c_s[model.particle_slices["negative"]].reshape(40, 12, -1)[i] for i in range(40)]).mean(0)
mean_p = np.array([weights @ c_s[model.particle_slices["positive"]].reshape(40, 12, -1)[i] for i in range(40)]).mean(0)
U_mean = evaluate(param.p.U, mean_p / param.p.c_max, 298.15) - evaluate(param.n.U, mean_n / param.n.c_max, 298.15)
phi_s = solution["Electrode potential [V]"].entries
U_p, U_n = (solution[f"{k} electrode open-circuit potential [V]"].entries.mean(0) for k in ("Positive", "Negative"))
# snippet: split
pos, neg = slice(0, 40), slice(40, 80)  # electrode nodes
phi_e_p, phi_e_n = phi_e[:40].mean(0), phi_e[-40:].mean(0)
solid = (phi_s[0] - phi_s[pos].mean(0)) - (phi_s[-1] - phi_s[neg].mean(0))
parts = {
    "particles": U_p - U_n - U_mean,
    "reaction, positive": eta[pos].mean(0),
    "reaction, negative": -eta[neg].mean(0),
    "electrolyte": phi_e_p - phi_e_n,
    "electrodes": solid,
}
closure = solution["Voltage [V]"].entries - U_mean - sum(parts.values())
# snippet: end
figure, (a, b) = panels(2, height=2.2)
minutes = solution.t / 60
a.plot(minutes, U_mean, color="#6b7780", ls="--", label="equilibrium")
a.plot(minutes, solution[VOLTAGE].entries, label="terminal")
a.set(title="Voltage [V]", xlabel="Time [min]")
a.legend()
for name, part in parts.items():
    b.plot(minutes, 1e3 * part, label=name, **({"color": "#6b7780"} if name == "electrodes" else {}))
b.set(title="Contribution [mV]", xlabel="Time [min]")
b.set_ylim(-230, 8)
b.legend(loc="lower left")
save(figure, "overpotentials")
record(
    "ch05_split",
    closure=np.abs(closure).max(),
    time=[600, 1800, 3000],
    **{k.replace(", ", "_"): v[[60, 180, 300]] * 1e3 for k, v in parts.items()},
    total=1e3 * (solution[VOLTAGE].entries - U_mean)[[60, 180, 300]],
)
loss = {}
for name, electrode, c_s_surf in (
    ("positive", param.p, 0.7 * param.p.c_max),
    ("negative", param.n, 0.5 * param.n.c_max),
):
    j0 = float(electrode.j0(casadi.DM(1000.0), casadi.DM(c_s_surf), 298.15))
    i_loc = ONE_C / (electrode.a * electrode.L)
    loss[name] = {
        "j0": j0,
        "local_current": i_loc,
        "specific_area": electrode.a,
        "eta_mV": 2e3 * param.R * 298.15 / param.F * np.arcsinh(i_loc / 2 / j0),
        "charge_transfer_resistance": param.R * 298.15 / param.F / j0,
    }
record("ch05_kinetics", **loss)
