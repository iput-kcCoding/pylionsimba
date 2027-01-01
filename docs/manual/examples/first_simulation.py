"""Discharge a cell at 1C and plot the result."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pybamm

import pylionsimba

values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.9)
options = {"particle": "Fickian diffusion", "MATLAB quirks": "false"}
model = pylionsimba.LIONSIMBA(options, values)
simulation = pylionsimba.Simulation(model)
solution = simulation.solve(3600, current_density=-29.23)

print(solution.termination, f"at {solution.t[-1]:.0f} s")
voltage = solution["Voltage [V]"]
temperature = solution["Cell temperature [K]"]
print(f"Voltage after 10 min: {voltage(600.0):.3f} V")
print(f"Highest temperature: {temperature.entries.max() - 273.15:.1f} degC")

figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), layout="constrained")
axes[0].plot(solution.t / 60, voltage.entries, color="#257DE0")
axes[0].set(xlabel="Time [min]", ylabel="Voltage [V]")
axes[1].plot(solution.t / 60, temperature.entries[-1] - 273.15, color="#F47230")
axes[1].set(xlabel="Time [min]", ylabel="Temperature [$\\degree$C]")
figure.savefig("first_simulation.pdf")
