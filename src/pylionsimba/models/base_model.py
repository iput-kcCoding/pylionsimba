from __future__ import annotations

import casadi
import numpy as np
import numpy.typing as npt


class BaseModel:
    """
    Semi-explicit differential-algebraic model written with CasADi expressions.

    Attributes
    ----------
    states : dict
        Symbols of the differential states.
    algebraic_states : dict
        Symbols of the algebraic states.
    rhs : dict
        Time derivatives, keyed like ``states``.
    algebraic : dict
        Residuals that must vanish.
    initial_conditions : dict
        Initial values of all states. Algebraic values are only a first guess.
    scales : dict
        Typical magnitude of each state, used to scale the solver variables.
    residual_scales : dict
        Typical magnitude of each algebraic residual.
    variables : dict
        Output expressions, keyed by a description with units.
    events : dict
        Expressions that become negative when the event triggers.
    """

    def __init__(self, name: str = "Unnamed model") -> None:
        self.name = name
        self.states: dict[str, casadi.SX] = {}
        self.algebraic_states: dict[str, casadi.SX] = {}
        self.rhs: dict[str, casadi.SX] = {}
        self.algebraic: dict[str, casadi.SX] = {}
        self.initial_conditions: dict[str, npt.NDArray[np.float64]] = {}
        self.scales: dict[str, npt.NDArray[np.float64]] = {}
        self.residual_scales: dict[str, float] = {}
        self.variables: dict[str, casadi.SX] = {}
        self.events: dict[str, casadi.SX] = {}

    @staticmethod
    def concatenate(expressions: dict[str, casadi.SX]) -> casadi.SX:
        """Stack the values of a dictionary into one column vector."""
        return casadi.vertcat(*expressions.values())

    @property
    def x(self) -> casadi.SX:
        """Differential state vector."""
        return self.concatenate(self.states)

    @property
    def z(self) -> casadi.SX:
        """Algebraic state vector."""
        return self.concatenate(self.algebraic_states)

    def rhs_in_order(self) -> list[casadi.SX]:
        """Time derivatives in the order of the state vector."""
        return [self.rhs[name] for name in self.states]

    def _stack(self, values, names):
        return np.concatenate([np.atleast_1d(values[name]) for name in names])

    @property
    def x0(self) -> npt.NDArray[np.float64]:
        """Initial differential state."""
        return self._stack(self.initial_conditions, self.states)

    @property
    def z0(self) -> npt.NDArray[np.float64]:
        """First guess of the initial algebraic state."""
        return self._stack(self.initial_conditions, self.algebraic_states)

    @property
    def x_scale(self) -> npt.NDArray[np.float64]:
        """Scales of the differential state vector."""
        return self._stack(self.scales, self.states)

    @property
    def z_scale(self) -> npt.NDArray[np.float64]:
        """Scales of the algebraic state vector."""
        return self._stack(self.scales, self.algebraic_states)

    @property
    def algebraic_scale(self) -> npt.NDArray[np.float64]:
        """Scales of the algebraic residual vector."""
        return np.concatenate(
            [
                np.full(residual.shape[0], self.residual_scales[name])
                for name, residual in self.algebraic.items()
            ]
        )
