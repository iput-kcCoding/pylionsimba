"""Chapter 18: extended Kalman filter for the state of charge, with a P2D cell as plant."""

from __future__ import annotations

import numpy as np

import pylionsimba
from bookutils import ONE_C, SOC, TEMPERATURE, VOLTAGE, get_values, mesh, panels, record, rms, save, table
from pylionsimba.control import ExtendedKalmanFilter

OPTIONS = {
    "particle": "Fickian diffusion",
    "particle mesh": "Chebyshev",
    "thermal": "lumped with entropic heat",
    "MATLAB quirks": "false",
}
DT = 10.0


def drive_profile(seed, n):
    """Random steps of 30 to 120 s between 1C discharge and C/2 charge, with rests."""
    rng, profile = np.random.default_rng(seed), []
    while len(profile) < n:
        level = rng.choice([-1.0, -0.7, -0.4, -0.2, 0.0, 0.5], p=[0.15, 0.2, 0.25, 0.1, 0.15, 0.15])
        profile += [level * ONE_C] * rng.integers(3, 13)
    return np.array(profile[:n])


def simulate_plant(soc, current):
    simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA(OPTIONS, get_values(soc), mesh(15)))
    control = pylionsimba.PiecewiseConstant([DT] * current.size, list(current))
    s = simulation.solve(DT * current.size, current_density=control, dt=DT, check_events=False)
    grid = DT * np.arange(current.size + 1)
    return {"voltage": s[VOLTAGE](grid), "temperature": s[TEMPERATURE](grid)[0], "soc": s[SOC](grid)}


reduced = pylionsimba.ReducedModel("Torchio2016")


def run(plant, current, guess, seed=0, voltage_bias=0.0, current_gain=1.0, open_loop=False, **tuning):
    """Filter with noisy measurements. The plant voltage belongs to the current before the step."""
    rng = np.random.default_rng(seed)
    # snippet: loop
    estimator = ExtendedKalmanFilter(reduced, dt=DT, initial_soc=guess, **tuning)
    estimate, deviation = [], []
    previous = 0.0
    for k, applied in enumerate(current):
        voltage = plant["voltage"][k] + voltage_bias + rng.normal(0, 1e-3)
        temperature = plant["temperature"][k] + rng.normal(0, 0.1)
        if not open_loop:
            estimator.update(voltage, temperature, previous)
        estimate.append(estimator.soc)
        deviation.append(estimator.soc_std)
        previous = current_gain * applied  # reading of the current sensor
        estimator.predict(previous)
    # snippet: end
    return np.array(estimate), np.array(deviation)


# snippet: observability
def observability(soc, current_density, steps=30):
    """Singular values of the sensitivity of a voltage record to the initial state."""
    estimator = ExtendedKalmanFilter(reduced, DT, soc)
    x, transition, rows = reduced.get_initial_state(soc), np.eye(reduced.n_states), []
    for _ in range(steps):
        _, output_jacobian = estimator._measurement(x, current_density)
        rows.append(np.asarray(output_jacobian)[0] @ transition)
        x_next, step_jacobian = estimator._prediction(x, current_density)
        x, transition = np.asarray(x_next).ravel(), np.asarray(step_jacobian) @ transition
    return np.array(rows)


# snippet: end


def main():
    n = 360
    current = drive_profile(3, n)
    plant = simulate_plant(0.9, current)
    truth = plant["soc"][:-1]
    late = np.arange(n) >= 60
    cases = {
        "nominal": {"guess": 0.7},
        "integration of the current only": {"guess": 0.7, "open_loop": True},
        "current sensor +2\\,\\%": {"guess": 0.7, "current_gain": 1.02},
        "voltage sensor +5\\,mV": {"guess": 0.7, "voltage_bias": 5e-3},
        "constant noise model": {"guess": 0.7, "model_voltage_std": 0.0},
        "voltage noise 1\\,mV": {"guess": 0.7, "model_voltage_std": 0.0, "voltage_std": 1e-3},
    }
    rows, results = [], {}
    for name, options in cases.items():
        estimate, deviation = run(plant, current, **options)
        e = 100 * (estimate - truth)
        results[name] = {
            "rms": rms(e[late]),
            "max": np.abs(e[late]).max(),
            "std": 100 * deviation[late].mean(),
            "mean": e[late].mean(),
        }
        rows.append([name, *(f"{results[name][k]:.2f}" for k in ("rms", "max", "std"))])
    table("filter", rows)
    figure, (a, b, c, d) = panels(4)
    minutes = DT * np.arange(n) / 60
    a.step(minutes, current, where="post")
    a.set_title("Current density [A m$^{-2}$]")
    b.plot(minutes, plant["voltage"][:-1])
    b.set_title("Voltage [V]")
    estimate, deviation = run(plant, current, guess=0.7)
    open_estimate, _ = run(plant, current, guess=0.7, open_loop=True)
    c.plot(minutes, 100 * truth, color="#22303c", label="plant")
    c.plot(minutes, 100 * estimate, label="filter")
    c.plot(minutes, 100 * open_estimate, color="#f47230", ls="--", label="integration only")
    c.set(title="State of charge [%]", xlabel="Time [min]")
    c.legend()
    d.plot(minutes, 100 * (estimate - truth))
    d.fill_between(
        minutes, -200 * deviation, 200 * deviation, color="#257de0", alpha=0.15, lw=0, label="two standard deviations"
    )
    d.set(title="Error of the filter [percentage points]", xlabel="Time [min]", ylim=(-6, 6))
    d.legend()
    save(figure, "filter")

    bias = {}
    for rate in (0.25, 0.5, 1.0, 1.5, 2.0):
        steps = np.full(int(0.55 * 3600 / rate / DT), rate * ONE_C)
        p = simulate_plant(0.2, steps)
        estimate, deviation = run(p, steps, guess=0.3)
        e = 100 * (estimate - p["soc"][:-1])
        k = len(e) // 3
        bias[rate] = e[k:].mean(), np.abs(e[k:]).max(), 100 * deviation[k:].mean()
    table(
        "filter_bias",
        [[f"{r:g}C", *(f"{v:+.1f}" if i == 0 else f"{v:.1f}" for i, v in enumerate(b))] for r, b in bias.items()],
    )

    grid = np.linspace(0.05, 0.95, 37)
    param = reduced.param
    direction = np.zeros(reduced.n_states)
    direction[:2] = param.x_100 - param.x_0, param.y_100 - param.y_0
    sensitivity = [1e3 * np.abs(observability(s, 0.0, 1)[0] @ direction) / 100 for s in grid]
    singular = np.linalg.svd(observability(0.5, 15.0) * 1e3, compute_uv=False)
    independent = np.array([observability(0.5, 15.0) @ np.eye(reduced.n_states)[i] for i in (0, 1)]) * 1e3
    figure, (a, b) = panels(2, height=2.0)
    a.plot(100 * grid, sensitivity)
    a.set(title="Slope of the open-circuit voltage [mV per %]", xlabel="State of charge [%]", ylim=(0, None))
    b.semilogy(np.arange(1, singular.size + 1), singular, "o", ms=4)
    b.set(title="Singular values of the voltage record [mV]", xlabel="Direction")
    save(figure, "observability")
    record(
        "ch18_filter",
        cases=results,
        bias=bias,
        singular=singular,
        slope=dict(zip(np.round(grid, 3)[::6], sensitivity[::6], strict=True)),
        min_slope=(grid[np.argmin(sensitivity)], min(sensitivity)),
        collinearity=np.dot(*independent) / np.prod(np.linalg.norm(independent, axis=1)),
        time_to_2_percent=float(minutes[np.nonzero(np.abs(run(plant, current, guess=0.7)[0] - truth) > 0.02)[0][-1]]),
    )


if __name__ == "__main__":
    main()
