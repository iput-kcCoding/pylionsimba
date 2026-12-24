"""Compare the Python port with the output of ``export_reference.m``."""

from __future__ import annotations

import argparse

import numpy as np
import pybamm
from scipy.io import loadmat

import pylionsimba

CASES = {
    "pde_1C": (0.8551, {}),
    "isothermal_1C": (0.8551, {"thermal": "isothermal"}),
    "lumped_charge": (0.2, {"thermal": "lumped"}),
    "polynomial_2C": (0.8551, {"particle": "quartic profile"}),
    "fick_1C": (0.8551, {"particle": "Fickian diffusion"}),
    "ageing_charge": (0.2, {"SEI": "tafel"}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="file written by export_reference.m")
    contents = loadmat(parser.parse_args().reference, squeeze_me=True)
    for name, (soc, options) in CASES.items():
        reference = {
            key: np.atleast_1d(contents[name][key].item())
            for key in ("t", "V", "input")
        }
        suffix = "_isothermal" if options.get("thermal") == "isothermal" else ""
        values = pylionsimba.set_initial_soc(
            pybamm.ParameterValues(f"Torchio2016{suffix}"), soc
        )
        solution = pylionsimba.Simulation(
            pylionsimba.LIONSIMBA(options, values), rtol=1e-8, atol=1e-8
        ).solve(
            reference["t"][-1],
            current_density=float(reference["input"][0]),
            dt=5.0,
            check_events=False,
        )
        # The first MATLAB sample can precede the application of the current
        t, voltage = reference["t"][1:], reference["V"][1:]
        error = 1e6 * (solution["Voltage [V]"](t) - voltage)
        print(f"{name}: maximum voltage difference {np.abs(error).max():.2f} uV")


if __name__ == "__main__":
    main()
