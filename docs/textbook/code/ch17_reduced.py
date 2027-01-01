"""Chapter 17: accuracy of the reduced model and the value of its parts."""

from __future__ import annotations

import time

import casadi
import numpy as np

import pylionsimba
from bookutils import ONE_C, PLATING, TEMPERATURE, VOLTAGE, get_values, mesh, panels, record, rms, save, table

# snippet: reduced
reduced = pylionsimba.ReducedModel("Torchio2016", electrolyte_pts=(3, 1, 3), reaction_modes=1)
x0 = reduced.get_initial_state(soc=0.2)
states, outputs = reduced.simulate(x0, current_density=np.full(90, 29.23), dt=10.0)
voltage, soc, temperature, plating_potential = outputs[:, :4].T
# snippet: end

OPTIONS = {
    "particle": "Fickian diffusion",
    "particle mesh": "Chebyshev",
    "thermal": "lumped with entropic heat",
    "MATLAB quirks": "false",
}
T_END, DT = 900, 10.0
cases = [(0.9, -2), (0.9, -1), (0.9, -0.5), (0.2, 0.5), (0.2, 1), (0.2, 1.5), (0.2, 2)]
full = {}
for soc, rate in cases:
    simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA(OPTIONS, get_values(soc), mesh(20)))
    full[soc, rate] = simulation.solve(T_END, current_density=rate * ONE_C, dt=DT, check_events=False)
variants = {
    "no modes": pylionsimba.ReducedModel(reaction_modes=0),
    "1 mode": reduced,
    "3 modes": pylionsimba.ReducedModel(reaction_modes=3),
    "1 mode, 6+3+6 volumes": pylionsimba.ReducedModel(electrolyte_pts=(6, 3, 6)),
    "1 mode, 2+1+2 volumes": pylionsimba.ReducedModel(electrolyte_pts=(2, 1, 2)),
}
errors, traces = {}, {}
for name, model in variants.items():
    errors[name] = {}
    for (soc, rate), s in full.items():
        _, y = model.simulate(model.get_initial_state(soc), np.full(91, rate * ONE_C), DT)
        n = len(s.t)
        v = 1e3 * (y[:n, 0] - s[VOLTAGE].entries)
        p = 1e3 * (y[:n, 3] - s[PLATING].entries)
        errors[name][f"{soc}, {rate}"] = {
            "voltage": rms(v),
            "voltage_mean": v.mean(),
            "plating": np.abs(p).max(),
            "temperature": np.abs(y[:n, 2] - s[TEMPERATURE].entries[0]).max(),
        }
        traces[name, soc, rate] = y[:n]
table(
    "reduced",
    [
        [
            name,
            str(model.n_states),
            *(f"{errors[name][k]['voltage']:.1f}" for k in ("0.9, -1", "0.9, -2", "0.2, 1", "0.2, 2")),
            f"{errors[name]['0.2, 2']['plating']:.0f}",
        ]
        for name, model in variants.items()
    ],
)
figure, axes = panels(4)
for (soc, rate), color in (((0.2, 2), "#f47230"), ((0.2, 1), "#257de0"), ((0.9, -1), "#00b894")):
    s, y = full[soc, rate], traces["1 mode", soc, rate]
    m = s.t / 60
    label = f"{abs(rate):g}C {'charge' if rate > 0 else 'discharge'}"
    for axis, a, b in zip(
        axes[:3],
        (s[VOLTAGE].entries, 1e3 * s[PLATING].entries, s[TEMPERATURE].entries[0] - 273.15),
        (y[:, 0], 1e3 * y[:, 3], y[:, 2] - 273.15),
        strict=True,
    ):
        axis.plot(m, a, color=color, label=label)
        axis.plot(m, b, color=color, ls="--", lw=1)
for axis, title in zip(
    axes, ("Voltage [V]", "Plating potential [mV]", "Temperature [°C]", "RMS error of the voltage [mV]"), strict=True
):
    axis.set_title(title)
axes[0].legend()
rates = [r for _, r in cases]
for name, style in (("no modes", "--s"), ("1 mode", "-o"), ("3 modes", "-.^")):
    axes[3].plot(rates, [e["voltage"] for e in errors[name].values()], style, ms=3.5, label=name)
axes[3].set_xlabel("C-rate (positive on charge)")
axes[3].legend()
for axis in axes[:3]:
    axis.set_xlabel("Time [min]")
save(figure, "reduced")
J = np.asarray(reduced._rhs_jacobian(reduced.get_initial_state(0.5), 0.0))
rates = np.sort(-np.linalg.eigvals(J).real)
step = reduced.get_step_function(10.0)
x = reduced.get_initial_state(0.5)
clock = time.perf_counter()
for _ in range(2000):
    step(x, 20.0)
cost = (time.perf_counter() - clock) / 2000
p = reduced.param
nu = {}
for name, e, sto in (("positive", p.p, 0.7), ("negative", p.n, 0.45)):
    j0 = float(e.j0(1000.0, casadi.DM(sto * e.c_max), 298.15))
    z = casadi.SX.sym("z")
    slope = float(casadi.Function("s", [z], [casadi.jacobian(e.U(z, 298.15), z)])(sto))
    kinetic, diffusive = p.R * 298.15 / p.F / j0, -slope * e.R / (5 * float(e.D(sto, 298.15)) * e.c_max * p.F)
    ohmic = e.a * e.L**2 / float(e.kappa_e(1000.0, 298.15))
    nu[name] = {
        "kinetic": kinetic,
        "diffusive": diffusive,
        "ohmic": ohmic,
        "nu": np.sqrt(ohmic / (kinetic + diffusive)),
        "slope": slope,
    }
record(
    "ch17_reduced",
    errors=errors,
    time_constants=1 / rates[rates > 1e-9],
    conserved=int((rates <= 1e-9).sum()),
    substeps_10s=reduced.get_substeps(10.0),
    step_cost_us=1e6 * cost,
    nu=nu,
)
