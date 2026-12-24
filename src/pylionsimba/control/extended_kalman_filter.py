from __future__ import annotations

import casadi
import numpy as np
import numpy.typing as npt

from pylionsimba.models import ReducedModel


class ExtendedKalmanFilter:
    """
    State estimator that uses measurements of terminal voltage and temperature.

    Parameters
    ----------
    model : :class:`pylionsimba.ReducedModel`
        Prediction model.
    dt : float
        Sample time [s].
    initial_soc : float
        First guess of the state of charge, between 0 and 1.
    initial_temperature : float, optional
        First guess of the temperature [K].
    soc_std : float, optional
        Standard deviation of the first guess of the state of charge.
    voltage_std : float, optional
        Standard deviation [V] of the voltage residual at rest.
    model_voltage_std : float, optional
        Extra standard deviation [V] at 1C from the error of the reduced model. It
        grows with the square of the current, like that error.
    temperature_std : float, optional
        Standard deviation [K] of the temperature residual.
    process_covariance : numpy.ndarray, optional
        Covariance added in every prediction, in scaled states.
    """

    def __init__(
        self,
        model: ReducedModel,
        dt: float,
        initial_soc: float,
        initial_temperature: float | None = None,
        soc_std: float = 0.1,
        voltage_std: float = 0.005,
        model_voltage_std: float = 0.01,
        temperature_std: float = 0.3,
        process_covariance: npt.NDArray[np.float64] | None = None,
    ) -> None:
        self.model = model
        x, u = casadi.MX.sym("x", model.n_states), casadi.MX.sym("i_cell")
        x_next = model.get_step_function(dt)(x, u)
        outputs = model.output_function(x, u)
        measured = casadi.vertcat(outputs[0], outputs[2])
        self._prediction = casadi.Function(
            "prediction", [x, u], [x_next, casadi.jacobian(x_next, x)]
        )
        self._measurement = casadi.Function(
            "measurement", [x, u], [measured, casadi.jacobian(measured, x)]
        )
        self.x = model.get_initial_state(initial_soc, initial_temperature)

        # Cyclable lithium is conserved, so both electrodes share one uncertainty
        param = model.param
        direction = np.zeros(model.n_states)
        direction[:2] = param.x_100 - param.x_0, param.y_100 - param.y_0
        independent = model.join_states(1e-3, 1e-3, 1e-3, 1e-2, 0.05)
        self.covariance = soc_std**2 * np.outer(direction, direction)
        self.covariance += np.diag(independent**2)
        if process_covariance is None:
            # A loose temperature keeps errors of the heat model out of the other states
            process_std = model.join_states(2e-5, 1e-4, 1e-4, 1e-3, 3e-2)
            process_covariance = np.diag(process_std**2)
        self.process_covariance = process_covariance
        self.voltage_std = voltage_std
        self.model_voltage_std = model_voltage_std
        self.temperature_std = temperature_std
        window = param.n.c_max * (param.x_100 - param.x_0)
        capacity = window * param.n.epsilon_s * param.n.L * param.F
        self._one_c_current = capacity / 3600
        self._lower = model.join_states(1e-3, -1, -1, 0.02, -10)
        self._upper = model.join_states(0.999, 1, 1, 5.0, 10)

    @property
    def soc(self) -> float:
        """Estimated state of charge."""
        return float(self.model.output_function(self.x, 0)[1])

    @property
    def soc_std(self) -> float:
        """Standard deviation of the estimated state of charge."""
        param = self.model.param
        return float(np.sqrt(self.covariance[0, 0]) / (param.x_100 - param.x_0))

    def _get_measurement_covariance(self, current_density):
        c_rate = current_density / self._one_c_current
        voltage_std = np.hypot(self.voltage_std, self.model_voltage_std * c_rate**2)
        return np.diag([voltage_std**2, self.temperature_std**2])

    def predict(self, current_density: float) -> None:
        """
        Propagate the estimate over one sample.

        Parameters
        ----------
        current_density : float
            Current density [A.m-2] applied during the sample.
        """
        x_next, jacobian = self._prediction(self.x, current_density)
        jacobian = np.asarray(jacobian)
        self.x = np.asarray(x_next).ravel()
        self.covariance = (
            jacobian @ self.covariance @ jacobian.T + self.process_covariance
        )

    def update(
        self, voltage: float, temperature: float, current_density: float
    ) -> npt.NDArray[np.float64]:
        """
        Correct the estimate with one measurement.

        Parameters
        ----------
        voltage : float
            Measured terminal voltage [V].
        temperature : float
            Measured cell temperature [K].
        current_density : float
            Current density [A.m-2] at the instant of the measurement.

        Returns
        -------
        numpy.ndarray
            Innovation of voltage [V] and temperature [K].
        """
        predicted, jacobian = self._measurement(self.x, current_density)
        jacobian = np.asarray(jacobian)
        innovation = np.array([voltage, temperature]) - np.asarray(predicted).ravel()
        noise = self._get_measurement_covariance(current_density)
        cross = self.covariance @ jacobian.T
        gain = np.linalg.solve(jacobian @ cross + noise, cross.T).T
        self.x = np.clip(self.x + gain @ innovation, self._lower, self._upper)
        # Joseph form keeps the covariance positive semi-definite
        reduction = np.eye(self.x.size) - gain @ jacobian
        self.covariance = (
            reduction @ self.covariance @ reduction.T + gain @ noise @ gain.T
        )
        return innovation
