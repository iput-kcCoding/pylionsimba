"""Chapter 1: a first discharge and a look inside the cell."""

from __future__ import annotations

import numpy as np

# snippet: first
import pybamm

import pylionsimba

values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.9)
model = pylionsimba.LIONSIMBA({"particle": "Fickian diffusion", "MATLAB quirks": "false"}, values)
simulation = pylionsimba.Simulation(model)
solution = simulation.solve(3600, current_density=-29.23)

print(solution.termination, solution.t[-1])
voltage = solution["Voltage [V]"].entries
temperature = solution["Cell temperature [K]"].entries  # nodes x times
# snippet: end

from bookutils import C_E, ONE_C, PHI_E, get_values, mesh, panels, positions, record, save

record(
    "ch01_first",
    termination=solution.termination,
    end_time=solution.t[-1],
    final_voltage=voltage[-1],
    final_soc=solution["State of charge"].entries[-1],
    temperature_rise=temperature[:, -1].max() - 298.15,
    solve_time=solution.solve_time,
    differential_states=model.x.shape[0],
    algebraic_states=model.z.shape[0],
)

fine = pylionsimba.LIONSIMBA({"particle": "Fickian diffusion", "MATLAB quirks": "false"}, get_values(0.9), mesh(30))
inside = pylionsimba.Simulation(fine).solve(3000, current_density=-ONE_C, dt=5)
figure, (a, b, c, d) = panels(4)
minutes = solution.t / 60
a.plot(minutes, voltage)
a.set(title="Terminal voltage [V]", xlabel="Time [min]")
b.plot(minutes, temperature[0] - 273.15)
b.set(title="Cell temperature [°C]", xlabel="Time [min]")
x = positions(fine)
for seconds, color in ((10, "#9cc4f2"), (120, "#5a9fe8"), (600, "#257de0"), (3000, "#123f72")):
    k = int(seconds / 5)
    c.plot(x, inside[C_E].entries[:, k], color=color, label=f"{seconds} s")
    d.plot(x, 1e3 * inside[PHI_E].entries[:, k], color=color)
for axis in (c, d):
    axis.axvspan(80, 105, color="#f4f6f8", zorder=0)
    axis.set_xlabel("Distance from the positive collector [µm]")
c.set_title("Electrolyte concentration [mol m$^{-3}$]")
d.set_title("Electrolyte potential [mV]")
c.legend(ncols=2)
save(figure, "first")
concentration = inside[C_E].entries[:, -1]
record(
    "ch01_profiles", left=concentration[0], right=concentration[-1], potential_drop=np.ptp(inside[PHI_E].entries[:, -1])
)
