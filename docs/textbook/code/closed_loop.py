"""Closed-loop charging of a P2D cell: predictive control and simpler laws."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pylionsimba
from bookutils import PLATING, SOC, TEMPERATURE, VOLTAGE, get_values, mesh
from pylionsimba.control import AcadosChargingController, ChargingProblem, ExtendedKalmanFilter

PLANT = {
    "particle": "Fickian diffusion",
    "particle mesh": "Chebyshev",
    "thermal": "lumped with entropic heat",
    "MATLAB quirks": "false",
}
NAMES = ("t", "current", "voltage", "temperature", "plating", "soc", "estimate", "time", "success")
WARM = ChargingProblem(dt=20.0, horizon=15, max_temperature=308.15)
BUILD = Path(__file__).parents[1] / "build"


def get_plant(soc=0.2, diffusivity=1.0, **changes):
    """P2D cell with Fickian particles, not known to the controller."""
    values = get_values(soc, **changes)
    name = "Negative particle diffusivity [m2.s-1]"
    nominal = values[name]
    values[name] = lambda sto, T: diffusivity * nominal(sto, T)
    return pylionsimba.Simulation(pylionsimba.LIONSIMBA(PLANT, values, mesh(10)))


def get_controller(problem=WARM, name="nominal", rti=True, points=(3, 1, 3), **changes):
    """Predictive controller in generated C code."""
    model = pylionsimba.ReducedModel(get_values(**changes), electrolyte_pts=points)
    return AcadosChargingController(model, problem, rti, BUILD / name)


def charge(law, plant, dt=20.0, estimator=None, noise=True, t_end=7200.0, seed=0):
    """
    Apply ``law(state, voltage, temperature, last current)`` until the target is reached.

    The simulation goes on until the true state of charge is 0.8, so that all
    laws are compared at the same charge.
    """
    rng = np.random.default_rng(seed)
    solution, current, history = plant.solve(1.0, current_density=0.0), 0.0, []
    for step in range(int(t_end / dt)):
        voltage = solution[VOLTAGE].entries[-1] + noise * rng.normal(0, 1e-3)
        temperature = solution[TEMPERATURE].entries[0, -1] + noise * rng.normal(0, 0.1)
        if estimator is not None:
            estimator.update(voltage, temperature, current)
        result = law(estimator.x if estimator else None, voltage, temperature, current)
        current, time, success = result
        last = solution
        solution = plant.solve(dt, current_density=current, initial_state=last.last_state, check_events=False)
        if "failure" in solution.termination:
            # The P2D equations have no solution once the electrolyte is used up
            print(
                "plant stops at",
                step * dt,
                "s, lowest c_e",
                last["Electrolyte concentration [mol.m-3]"].entries[:, -1].min(),
            )
            break
        if estimator is not None:
            estimator.predict(current)
        # The worst value inside the sample, not only that at its end
        history.append(
            (
                (step + 1) * dt,
                current,
                solution[VOLTAGE].entries.max(),
                solution[TEMPERATURE].entries.max(),
                solution[PLATING].entries.min(),
                solution[SOC].entries[-1],
                estimator.soc if estimator else np.nan,
                time,
                success,
            )
        )
        if solution[SOC].entries[-1] >= 0.8:
            break
    return dict(zip(NAMES, np.array(history, dtype=float).T, strict=True))


def charge_mpc(controller, plant, guess=0.3, temperature=None, **options):
    """Output feedback with the Kalman filter."""
    estimator = ExtendedKalmanFilter(controller.model, controller.problem.dt, guess, temperature)

    def law(state, voltage, temperature, current):
        result = controller.solve(state, current)
        if result.success:
            return result.current_density, result.solve_time, True
        # Keep charging slowly if no solution is available
        return min(current, 0.2 * controller.problem.max_current_density), result.solve_time, False

    return charge(law, plant, controller.problem.dt, estimator, **options)


def summarise(history, soc=0.8):
    """Charging time to a state of charge, and the largest values on the way."""
    reached = history["soc"][-1] >= soc
    time = np.interp(soc, np.r_[0.2, history["soc"]], np.r_[0, history["t"]]) / 60 if reached else np.nan
    return {
        "time": time,
        "voltage": history["voltage"].max(),
        "temperature": history["temperature"].max() - 273.15,
        "plating": 1e3 * history["plating"].min(),
        "soc_end": history["soc"][-1],
        "failed": int((history["success"] == 0).sum()),
    }


def cc_cv(plant, current, voltage, dt=20.0):
    """Constant current, then constant voltage, until the state of charge is 0.8."""
    problem_soc = 0.8
    one = plant.solve(7200.0, current_density=current, dt=dt / 2)
    parts = [one]
    if one[SOC].entries[-1] < problem_soc - 1e-6:
        parts.append(plant.solve(7200.0, voltage=voltage, dt=dt / 2, initial_state=one.last_state))
    keys = {"voltage": VOLTAGE, "temperature": TEMPERATURE, "plating": PLATING, "soc": SOC}
    history = {k: np.concatenate([np.atleast_2d(p[n].entries)[0] for p in parts]) for k, n in keys.items()}
    offset = np.r_[0, np.cumsum([p.t[-1] for p in parts])]
    history["t"] = np.concatenate([p.t + o for p, o in zip(parts, offset, strict=False)])
    history["current"] = np.concatenate([p["Current density [A.m-2]"].entries for p in parts])
    history["success"] = np.ones_like(history["t"])
    return history


def tune_cc_cv(get_cell, problem, voltages=(4.0, 4.05, 4.1, 4.15, 4.2)):
    """Fastest constant-current constant-voltage charge that keeps all limits of a problem."""
    best = None
    for voltage in voltages:
        limits = {"Upper voltage cut-off [V]": voltage, "Upper state of charge cut-off": 0.8}
        plant = get_cell(**limits)
        low, high, found = 2.0, problem.max_current_density, None
        for k in range(12):
            value = high if k == 0 else (low + high) / 2
            try:
                s = summarise(history := cc_cv(plant, value, voltage), 0.7999)
                valid = (
                    s["temperature"] + 273.15 <= problem.max_temperature
                    and s["plating"] >= 1e3 * problem.min_plating_potential
                    and np.isfinite(s["time"])
                )
            except pylionsimba.exceptions.SolverError:
                valid = False
            if valid:
                low, found = value, (s["time"], value, voltage, history)
                if k == 0:
                    break
            else:
                high = value
        if found and (best is None or found[0] < best[0]):
            best = found
    return best
