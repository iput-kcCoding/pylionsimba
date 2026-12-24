from __future__ import annotations

import numpy as np
import pytest

import pylionsimba
from pylionsimba.control import (
    AcadosChargingController,
    ChargingController,
    ChargingProblem,
    ExtendedKalmanFilter,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def model():
    return pylionsimba.ReducedModel("Torchio2016")


class TestExtendedKalmanFilter:
    def test_converges_from_wrong_soc(self, model):
        rng = np.random.default_rng(0)
        dt, current = 10.0, 20.0
        step = model.get_step_function(dt)
        x = model.get_initial_state(0.3)
        estimator = ExtendedKalmanFilter(model, dt, initial_soc=0.5)
        initial_std = estimator.soc_std
        for _ in range(60):
            outputs = np.asarray(model.output_function(x, current)).ravel()
            estimator.update(
                outputs[0] + rng.normal(0, 1e-3),
                outputs[2] + rng.normal(0, 0.1),
                current,
            )
            assert np.linalg.eigvalsh(estimator.covariance).min() > -1e-12
            x = np.asarray(step(x, current)).ravel()
            estimator.predict(current)
        soc = float(model.output_function(x, 0)[1])
        assert estimator.soc == pytest.approx(soc, abs=0.01)
        assert estimator.soc_std < initial_std / 5


@pytest.fixture(scope="module")
def problem():
    return ChargingProblem(horizon=10, max_voltage=4.05, max_temperature=305.15)


@pytest.fixture(scope="module")
def reference(model, problem):
    controller = ChargingController(model, problem)
    return [controller.solve(model.get_initial_state(soc)) for soc in (0.3, 0.75)]


class TestChargingControllers:
    def test_ipopt(self, model, problem, reference):
        assert all(result.success for result in reference)
        for result in reference:
            outputs = model.output_function.map(problem.horizon)(
                result.states[:-1].T, result.inputs[None]
            )
            outputs = np.asarray(outputs)
            assert outputs[0].max() < problem.max_voltage + 1e-3
            assert outputs[2].max() < problem.max_temperature + 0.05
            assert outputs[3].min() > problem.min_plating_potential - 1e-3
        # Charging slows down close to the target
        assert reference[0].current_density > reference[1].current_density

    def test_acados_equals_ipopt(self, model, problem, reference, tmp_path):
        pytest.importorskip("acados_template")
        controller = AcadosChargingController(model, problem, code_directory=tmp_path)
        for soc, expected in zip((0.3, 0.75), reference, strict=True):
            result = controller.solve(model.get_initial_state(soc))
            assert result.success
            np.testing.assert_allclose(result.inputs, expected.inputs, atol=1e-2)
