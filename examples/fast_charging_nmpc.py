"""Closed-loop fast charging: P2D plant, Kalman filter and nonlinear MPC."""

from __future__ import annotations

import argparse

import numpy as np
import pybamm

import pylionsimba
from pylionsimba.control import (
    AcadosChargingController,
    ChargingController,
    ChargingProblem,
    ExtendedKalmanFilter,
)

PLATING = "Negative electrode surface potential difference at separator interface [V]"


def run(
    controller_type="ipopt",
    initial_soc=0.2,
    guessed_soc=0.3,
    diffusivity_scale=1.0,
    problem=None,
    t_end=3000.0,
    controller=None,
):
    """
    Charge a P2D cell under output feedback.

    Parameters
    ----------
    controller_type : str
        "ipopt", "acados" or "acados rti".
    initial_soc, guessed_soc : float
        State of charge of the plant, and the wrong first guess of the filter.
    diffusivity_scale : float
        Factor on the negative particle diffusivity of the plant only.
    problem : ChargingProblem, optional
        Optimal control problem.
    t_end : float
        Longest charging time [s].
    controller : object, optional
        Controller to reuse. The default is a new one of the given type.

    Returns
    -------
    dict
        Histories with one entry per sample.
    """
    problem = problem or ChargingProblem(dt=20.0, horizon=15)
    nominal = pybamm.ParameterValues("Torchio2016")
    plant_values = pylionsimba.set_initial_soc(nominal, initial_soc)
    diffusivity = nominal["Negative particle diffusivity [m2.s-1]"]
    plant_values["Negative particle diffusivity [m2.s-1]"] = lambda sto, T: (
        diffusivity_scale * diffusivity(sto, T)
    )
    options = {
        "thermal": "lumped with entropic heat",
        "particle": "Fickian diffusion",
        "MATLAB quirks": "false",
    }
    plant = pylionsimba.Simulation(pylionsimba.LIONSIMBA(options, plant_values))
    model = pylionsimba.ReducedModel(nominal)
    estimator = ExtendedKalmanFilter(model, problem.dt, guessed_soc)
    if controller is not None:
        pass
    elif controller_type == "ipopt":
        controller = ChargingController(model, problem)
    else:
        rti = controller_type == "acados rti"
        controller = AcadosChargingController(model, problem, real_time_iteration=rti)

    rng = np.random.default_rng(0)
    solution = plant.solve(1.0, current_density=0.0)
    current = 0.0
    names = ("t", "current", "voltage", "temperature", "plating", "soc", "estimate")
    history = {name: [] for name in (*names, "solve_time", "success")}
    for step in range(int(t_end / problem.dt)):
        voltage = solution["Voltage [V]"].entries[-1] + rng.normal(0, 1e-3)
        temperature = solution["Cell temperature [K]"].entries[0, -1]
        temperature += rng.normal(0, 0.1)
        estimator.update(voltage, temperature, current)
        result = controller.solve(estimator.x, current)
        if result.success:
            current = result.current_density
        else:
            # Keep charging slowly if no solution is available
            current = min(current, 0.2 * problem.max_current_density)
        solution = plant.solve(
            problem.dt,
            current_density=current,
            initial_state=solution.last_state,
            check_events=False,
        )
        estimator.predict(current)
        # Record the worst value inside the sample, not only at its end
        values = (
            (step + 1) * problem.dt,
            current,
            solution["Voltage [V]"].entries.max(),
            solution["Cell temperature [K]"].entries.max(),
            solution[PLATING].entries.min(),
            solution["State of charge"].entries[-1],
            estimator.soc,
            result.solve_time,
            result.success,
        )
        for name, value in zip(history, values, strict=True):
            history[name].append(value)
        if estimator.soc > problem.soc_target - 0.002:
            break
    return {name: np.array(values) for name, values in history.items()}


def plot(history, problem):
    """Save the closed-loop trajectories."""
    from plotting import plot_panels

    minutes = history["t"] / 60
    plot_panels(
        [
            (
                "State of charge",
                {
                    "P2D plant": (minutes, history["soc"]),
                    "Kalman filter": (minutes, history["estimate"]),
                },
            ),
            (
                "Current density [A m$^{-2}$]",
                {"P2D plant": (minutes, history["current"])},
                problem.max_current_density,
            ),
            (
                "Temperature [K]",
                {"P2D plant": (minutes, history["temperature"])},
                problem.max_temperature,
            ),
            (
                "Plating potential [V]",
                {"P2D plant": (minutes, history["plating"])},
                problem.min_plating_potential,
            ),
        ],
        "fast_charging_nmpc",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controller", choices=["ipopt", "acados", "acados rti"], default="ipopt"
    )
    arguments = parser.parse_args()
    problem = ChargingProblem(dt=20.0, horizon=15, max_temperature=308.15)
    history = run(arguments.controller, problem=problem)
    solve_time = 1e3 * history["solve_time"][1:]
    print(f"Charging time: {history['t'][-1] / 60:.1f} min")
    print(f"Highest voltage: {history['voltage'].max():.4f} V")
    print(f"Lowest plating potential: {1e3 * history['plating'].min():.1f} mV")
    print(f"Highest temperature: {history['temperature'].max():.2f} K")
    print(
        f"Solve time: mean {solve_time.mean():.2f}, p99 "
        f"{np.percentile(solve_time, 99):.2f}, max {solve_time.max():.2f} ms"
    )
    print(f"Failed solves: {np.count_nonzero(~history['success'])}")
    plot(history, problem)


if __name__ == "__main__":
    main()
