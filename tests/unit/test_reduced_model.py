from __future__ import annotations

import shutil
import subprocess

import casadi
import numpy as np
import pybamm
import pytest

import pylionsimba
from pylionsimba.exceptions import OptionError


@pytest.fixture(scope="module")
def model():
    return pylionsimba.ReducedModel("Torchio2016")


class TestReducedModel:
    def test_rest_state(self, model):
        x = model.get_initial_state(0.4)
        assert np.abs(np.asarray(model.rhs_function(x, 0))).max() < 1e-12
        assert float(model.output_function(x, 0)[1]) == pytest.approx(0.4)

    def test_step_function_converges(self, model):
        x = model.get_initial_state(0.5)
        coarse = np.asarray(model.get_step_function(10.0)(x, 29.23))
        fine = np.asarray(model.get_step_function(10.0, 200)(x, 29.23))
        assert np.abs(coarse - fine).max() < 1e-4

    @pytest.mark.parametrize(
        "current_density, tolerance", [(-14.6, 3e-3), (29.23, 1e-2)]
    )
    def test_against_full_model(self, model, current_density, tolerance):
        values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.5)
        options = {
            "thermal": "lumped with entropic heat",
            "particle": "Fickian diffusion",
            "MATLAB quirks": "false",
        }
        full = pylionsimba.Simulation(pylionsimba.LIONSIMBA(options, values))
        solution = full.solve(900, current_density=current_density, dt=10)
        _, outputs = model.simulate(
            model.get_initial_state(0.5), np.full(91, current_density), 10.0
        )
        difference = outputs[1:, 0] - solution["Voltage [V]"].entries[1:]
        assert np.sqrt(np.mean(difference**2)) < tolerance

    def test_bad_options(self):
        with pytest.raises(OptionError):
            pylionsimba.ReducedModel(thermal="x-full")
        with pytest.raises(OptionError):
            pylionsimba.ReducedModel(electrolyte_pts=(3, 0, 3))


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is not installed")
class TestExportC:
    @pytest.mark.parametrize("real, tolerance", [("double", 1e-12), ("float", 1e-4)])
    def test_generated_code(self, model, tmp_path, real, tolerance):
        source = model.export_c(tmp_path, dt=10.0, real=real)
        assert "malloc" not in source.read_text()
        library = tmp_path / "reduced_model.so"
        subprocess.run(
            ["gcc", "-O1", "-fPIC", "-shared", str(source), "-o", str(library), "-lm"],
            check=True,
        )
        if real == "float":
            values = self._call_float(library, model)
        else:
            step = casadi.external("step", str(library))
            values = np.asarray(step(model.get_initial_state(0.5), 29.23)).ravel()
        expected = model.get_step_function(10.0)(model.get_initial_state(0.5), 29.23)
        np.testing.assert_allclose(
            values, np.asarray(expected).ravel(), rtol=tolerance, atol=tolerance
        )

    @staticmethod
    def _call_float(library, model):
        import ctypes

        code = ctypes.CDLL(str(library))
        sizes = [ctypes.c_longlong() for _ in range(4)]
        code.step_work(*(ctypes.byref(size) for size in sizes))
        n_arg, n_res, n_iw, n_w = (max(1, size.value) for size in sizes)
        pointer = ctypes.POINTER(ctypes.c_float)
        x = (ctypes.c_float * model.n_states)(*model.get_initial_state(0.5))
        u, x_next = (ctypes.c_float * 1)(29.23), (ctypes.c_float * model.n_states)()
        arguments = (pointer * n_arg)(ctypes.cast(x, pointer), ctypes.cast(u, pointer))
        results = (pointer * n_res)(ctypes.cast(x_next, pointer))
        code.step(
            arguments,
            results,
            (ctypes.c_longlong * n_iw)(),
            (ctypes.c_float * n_w)(),
            0,
        )
        return np.array(x_next)
