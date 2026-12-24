"""Regenerate the tables of the README. Each table is written to a CSV file."""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pybamm

import pylionsimba

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
VOLTAGE = "Voltage [V]"
TEMPERATURE = "Cell temperature [K]"
PLATING = "Negative electrode surface potential difference at separator interface [V]"
ONE_C = 29.23


def write_table(name, rows):
    """Write dictionaries as rows of a CSV file and print them."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(name, *(f"{key}={value}" for key, value in row.items()), sep=" | ")


def get_values(soc, name="Torchio2016"):
    return pylionsimba.set_initial_soc(pybamm.ParameterValues(name), soc)


def solve_lionsimba(values, options, points, current_density, t_end, dt=30):
    mesh = {"x_p": points, "x_s": points, "x_n": points, "r_p": 12, "r_n": 12}
    options = {
        "particle": "Fickian diffusion",
        "particle mesh": "Chebyshev",
        "edge values": "extrapolated",
        "MATLAB quirks": "false",
        **options,
    }
    model = pylionsimba.LIONSIMBA(options, values, mesh)
    return pylionsimba.Simulation(model, 1e-7, 1e-7).solve(
        t_end, current_density=current_density, dt=dt, check_events=False
    )


def compare_with_pybamm():
    """Voltage and temperature against PyBaMM's DFN model on refined meshes."""
    rows = []
    for name, thermal, current_density in (
        ("Torchio2016", "isothermal", -30.0),
        ("Torchio2016", "x-full", -30.0),
        ("Torchio2016", "x-full", 58.0),
        ("Chen2020", "isothermal", -20.0),
        ("Torchio2016_isothermal", "isothermal", -30.0),
    ):
        values = pybamm.ParameterValues(name)
        if name.startswith("Torchio"):
            values = get_values(0.2 if current_density > 0 else 0.85, name)
        t_end = 900 if current_density > 30 else 1800
        for points in (20, 40, 80):
            solution = solve_lionsimba(
                values, {"thermal": thermal}, points, current_density, t_end
            )
            inputs = values.copy()
            area = solution.model.param.A_cc
            inputs["Current function [A]"] = -current_density * area
            mesh = {"x_p": points, "x_s": points, "x_n": points, "r_p": 6, "r_n": 6}
            reference = pybamm.Simulation(
                pybamm.lithium_ion.DFN({"thermal": thermal, "heat of mixing": "false"}),
                parameter_values=inputs,
                var_pts=mesh,
                solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-7),
            ).solve([0, t_end], t_interp=solution.t)
            error = solution[VOLTAGE].entries[1:]
            error = 1e3 * (error - reference["Terminal voltage [V]"](solution.t[1:]))
            T = np.atleast_2d(solution[TEMPERATURE].entries).mean(axis=0)
            T_reference = reference["Volume-averaged cell temperature [K]"](solution.t)
            rows.append(
                {
                    "parameter set": name,
                    "thermal": thermal,
                    "current density [A.m-2]": current_density,
                    "nodes per layer": points,
                    "voltage RMSE [mV]": round(np.sqrt(np.mean(error**2)), 2),
                    "voltage max error [mV]": round(np.abs(error).max(), 2),
                    "temperature max error [K]": round(
                        np.abs(T - T_reference).max(), 3
                    ),
                }
            )
    write_table("pybamm_dfn", rows)


def compare_reduced_model():
    """Reduced model against the P2D model with quartic particles."""
    rows = []
    reduced = pylionsimba.ReducedModel("Torchio2016")
    for soc, c_rate in (
        (0.9, -0.1), (0.9, -1), (0.9, -2),
        (0.2, 0.1), (0.2, 0.5), (0.2, 1), (0.2, 2),
    ):  # fmt: skip
        current_density = c_rate * ONE_C
        solution = solve_lionsimba(
            get_values(soc),
            {"thermal": "lumped with entropic heat", "edge values": "centroid"},
            20,
            current_density,
            900,
            dt=10,
        )
        _, outputs = reduced.simulate(
            reduced.get_initial_state(soc), np.full(91, current_density), 10.0
        )
        voltage = 1e3 * (outputs[:, 0] - solution[VOLTAGE].entries)
        plating = 1e3 * (outputs[:, 3] - solution[PLATING].entries)
        T = outputs[:, 2] - solution[TEMPERATURE].entries.reshape(-1, 91)[0]
        rows.append(
            {
                "initial SOC": soc,
                "C-rate (positive on charge)": c_rate,
                "voltage RMSE [mV]": round(np.sqrt(np.mean(voltage**2)), 1),
                "voltage max error [mV]": round(np.abs(voltage).max(), 1),
                "plating potential max error [mV]": round(np.abs(plating).max(), 1),
                "temperature max error [K]": round(np.abs(T).max(), 2),
            }
        )
    write_table("reduced_model", rows)


def run_closed_loop(case):
    """Sensitivity of closed-loop fast charging to controller and plant settings."""
    sys.path.insert(0, str(ROOT.parent / "examples"))
    from fast_charging_nmpc import run

    from pylionsimba.control import ChargingProblem

    settings = {"dt": 20.0, "horizon": 15, "max_temperature": 308.15}
    cases = {
        "nominal": [({}, {})],
        "horizon": [({"horizon": 5}, {}), ({"horizon": 30}, {})],
        "sample_time": [
            ({"dt": 10.0, "horizon": 30}, {}),
            ({"dt": 40.0, "horizon": 8}, {}),
        ],
        "plant": [
            ({}, {"diffusivity_scale": 0.7}),
            ({}, {"diffusivity_scale": 1.4}),
            ({}, {"guessed_soc": 0.2}),
        ],
    }
    rows = []
    for problem_changes, plant_changes in cases[case]:
        problem = ChargingProblem(**{**settings, **problem_changes})
        history = run("acados rti", problem=problem, **plant_changes)
        solve_time = 1e3 * history["solve_time"][1:]
        rows.append(
            {
                "changed": str({**problem_changes, **plant_changes} or "nominal"),
                "charging time [min]": round(history["t"][-1] / 60, 1),
                "final plant SOC": round(history["soc"][-1], 3),
                "max voltage [V]": round(history["voltage"].max(), 4),
                "max temperature [K]": round(history["temperature"].max(), 2),
                "min plating potential [mV]": round(1e3 * history["plating"].min(), 1),
                "max SOC error after 200 s": round(
                    np.abs(history["estimate"] - history["soc"])[
                        history["t"] > 200
                    ].max(),
                    3,
                ),
                "solve time mean [ms]": round(solve_time.mean(), 2),
                "solve time p99 [ms]": round(np.percentile(solve_time, 99), 2),
                "solve time max [ms]": round(solve_time.max(), 2),
                "failed solves": np.count_nonzero(~history["success"]),
            }
        )
    write_table(f"closed_loop_{case}", rows)


def record_environment():
    """Versions and hardware behind the results."""
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((x.split(":")[1].strip() for x in lines if "model name" in x), cpu)
    compiler = subprocess.run(
        ["gcc", "--version"], check=False, capture_output=True, text=True
    )
    rows = [
        {"item": "platform", "value": platform.platform()},
        {"item": "CPU", "value": cpu},
        {"item": "Python", "value": platform.python_version()},
        {"item": "compiler", "value": compiler.stdout.splitlines()[0]},
    ]
    for name in ("casadi", "numpy", "pybamm", "scipy"):
        rows.append({"item": name, "value": version(name)})
    write_table("environment", rows)


CLOSED_LOOP_CASES = ("nominal", "horizon", "sample_time", "plant")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ["pybamm", "reduced", "environment"]
    names += [f"closed_loop_{case}" for case in CLOSED_LOOP_CASES]
    parser.add_argument("tables", nargs="*", default=names, choices=names)
    for name in parser.parse_args().tables:
        if name == "pybamm":
            compare_with_pybamm()
        elif name == "reduced":
            compare_reduced_model()
        elif name == "environment":
            record_environment()
        else:
            run_closed_loop(name.removeprefix("closed_loop_"))


if __name__ == "__main__":
    main()
