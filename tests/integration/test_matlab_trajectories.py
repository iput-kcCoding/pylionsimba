from pathlib import Path

import numpy as np
import pybamm
import pytest
from scipy.io import loadmat

import pylionsimba

# Trajectories of the unmodified batteryModel.m with DASPK, see validation/octave
DATA = Path(__file__).parents[1] / "data"
CASES = {
    "pde_1C": (0.8551, {}),
    "isothermal_1C": (0.8551, {"thermal": "isothermal"}),
    "lumped_charge": (0.2, {"thermal": "lumped"}),
    "polynomial_2C": (0.8551, {"particle": "quartic profile"}),
    "fick_1C": (0.8551, {"particle": "Fickian diffusion"}),
    "ageing_charge": (0.2, {"SEI": "tafel"}),
}


@pytest.mark.integration
class TestMatlabTrajectories:
    @pytest.mark.parametrize("name", CASES)
    def test_voltage_and_states(self, name):
        reference = loadmat(DATA / f"octave_{name}.mat", squeeze_me=True)[name]
        t, y, current, voltage = (
            reference[key].item() for key in ("t", "Y", "input", "V")
        )
        soc, options = CASES[name]
        suffix = "_isothermal" if options.get("thermal") == "isothermal" else ""
        parameter_values = pylionsimba.set_initial_soc(
            pybamm.ParameterValues(f"Torchio2016{suffix}"), soc
        )
        model = pylionsimba.LIONSIMBA(options, parameter_values)
        solution = pylionsimba.Simulation(model, rtol=1e-8, atol=1e-8).solve(
            t[-1], current_density=float(current), dt=t[1], check_events=False
        )
        np.testing.assert_allclose(solution.t, t)
        np.testing.assert_allclose(
            solution["Voltage [V]"].entries, voltage, rtol=0, atol=1e-6
        )
        errors = (solution.x - y[:, : model.x.shape[0]]) / model.x_scale
        assert np.abs(errors).max() < 1e-4
