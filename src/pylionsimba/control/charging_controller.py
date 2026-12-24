from __future__ import annotations

import time
from dataclasses import dataclass

import casadi
import numpy as np
import numpy.typing as npt

from pylionsimba.models import ReducedModel

N_CONSTRAINTS = 3


@dataclass
class ControlResult:
    """
    Solution of one optimal control problem.

    Attributes
    ----------
    current_density : float
        Input to apply now [A.m-2].
    inputs, states : numpy.ndarray
        Predicted input and state trajectories.
    success : bool
        Whether the solver converged.
    status : str
        Message of the solver.
    iterations : int
        Number of nonlinear iterations.
    solve_time : float
        Time spent in the solver [s].
    """

    current_density: float
    inputs: npt.NDArray[np.float64]
    states: npt.NDArray[np.float64]
    success: bool
    status: str
    iterations: int
    solve_time: float


@dataclass
class ChargingProblem:
    """
    Fast charging with limits on voltage, temperature and plating potential.

    With the scaled input ``v = u / max_current_density``, the stage cost is ``soc_weight
    * (soc - soc_target)**2 + input_weight * v**2 + rate_weight * (v - v_previous)**2``. Limits are soft with a quadratic penalty and apply at the
    start and at the end of every interval.

    Parameters
    ----------
    dt : float
        Sample time [s].
    horizon : int
        Number of intervals.
    max_current_density : float
        Upper limit of the input [A.m-2]. The lower limit is zero.
    soc_target : float
        Target state of charge, between 0 and 1.
    max_voltage : float
        Voltage limit [V].
    max_temperature : float
        Temperature limit [K].
    min_plating_potential : float
        Lower limit [V] of the solid-electrolyte potential difference at the
        anode-separator interface. Lithium plating is possible below 0 V.
    soc_weight, terminal_weight, input_weight, rate_weight, slack_weight : float
        Weights of the cost function.
    """

    dt: float = 10.0
    horizon: int = 20
    max_current_density: float = 58.46
    soc_target: float = 0.8
    max_voltage: float = 4.2
    max_temperature: float = 313.15
    min_plating_potential: float = 0.02
    soc_weight: float = 100.0
    terminal_weight: float = 1000.0
    input_weight: float = 1e-3
    rate_weight: float = 10.0
    slack_weight: float = 1e4

    def get_constraints(self, model: ReducedModel, x, u) -> casadi.SX:
        """Limits written as expressions that must not exceed zero."""
        outputs = model.output_function(x, u)
        return casadi.vertcat(
            (outputs[0] - self.max_voltage) / 0.1,
            (outputs[2] - self.max_temperature) / 10,
            (self.min_plating_potential - outputs[3]) / 0.1,
        )

    def get_soc_error(self, model: ReducedModel, x) -> casadi.SX:
        """Distance to the target state of charge."""
        param = model.param
        return (x[0] - param.x_0) / (param.x_100 - param.x_0) - self.soc_target

    def get_state_bounds(
        self, model: ReducedModel
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Box in which the reduced model can be evaluated."""
        lower = model.join_states((0.005, 0.01), -2, -2, 0.02, -10)
        upper = model.join_states((0.995, 0.999), 2, 2, 6.0, 10)
        return lower, upper


class ChargingController:
    """
    Nonlinear model predictive controller that solves a multiple-shooting NLP by IPOPT.

    Parameters
    ----------
    model : :class:`pylionsimba.ReducedModel`
        Prediction model.
    problem : :class:`ChargingProblem`, optional
        Definition of the optimal control problem.
    tolerance : float, optional
        Convergence tolerance of IPOPT.
    n_threads : int, optional
        Number of threads that evaluate the dynamics.
    """

    def __init__(
        self,
        model: ReducedModel,
        problem: ChargingProblem | None = None,
        tolerance: float = 1e-8,
        n_threads: int = 4,
    ) -> None:
        self.model = model
        self.problem = problem = problem or ChargingProblem()
        n_x, n_u = model.n_states, problem.horizon
        self._step = step = model.get_step_function(problem.dt)
        x = casadi.MX.sym("x", n_x, n_u + 1)
        u = casadi.MX.sym("u", n_u)
        slack = casadi.MX.sym("slack", 2 * N_CONSTRAINTS, n_u)
        x_init = casadi.MX.sym("x_init", n_x)
        u_previous = casadi.MX.sym("u_previous")

        limits = casadi.Function(
            "limits",
            [model.x, model.u],
            [problem.get_constraints(model, model.x, model.u)],
        ).map(n_u)
        error = problem.get_soc_error(model, x[:, n_u])
        cost = problem.terminal_weight * error**2
        for k in range(n_u):
            error = problem.get_soc_error(model, x[:, k])
            cost += problem.soc_weight * error**2
        cost += problem.input_weight * casadi.sumsqr(u / problem.max_current_density)
        changes = u - casadi.vertcat(u_previous, u[:-1])
        cost += problem.rate_weight * casadi.sumsqr(
            changes / problem.max_current_density
        )
        cost += problem.slack_weight * casadi.sumsqr(slack)
        starts, ends = x[:, :-1], x[:, 1:]
        equalities = [
            x[:, 0] - x_init,
            casadi.vec(ends - step.map(n_u, "thread", n_threads)(starts, u.T)),
        ]
        inequalities = casadi.vertcat(limits(starts, u.T), limits(ends, u.T)) - slack

        n_equalities, n_slack = n_x * (n_u + 1), slack.numel()
        lower, upper = problem.get_state_bounds(model)
        # The first state is fixed by the estimate, which may lie outside the box
        free = np.full(n_x, np.inf)
        self._bounds = {
            "lbx": np.r_[-free, np.tile(lower, n_u), np.zeros(n_u + n_slack)],
            "ubx": np.r_[
                free,
                np.tile(upper, n_u),
                np.full(n_u, problem.max_current_density),
                np.full(n_slack, np.inf),
            ],
            "lbg": np.r_[np.zeros(n_equalities), np.full(n_slack, -np.inf)],
            "ubg": np.zeros(n_equalities + n_slack),
        }
        self._solver = casadi.nlpsol(
            "charging",
            "ipopt",
            {
                "x": casadi.vertcat(casadi.vec(x), u, casadi.vec(slack)),
                "f": cost,
                "g": casadi.vertcat(*equalities, casadi.vec(inequalities)),
                "p": casadi.vertcat(x_init, u_previous),
            },
            {
                "print_time": False,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.tol": tolerance,
                "ipopt.max_iter": 300,
            },
        )
        self._guess = None

    def _get_guess(self, x_init):
        """Simulated trajectory with a moderate current."""
        n_u = self.problem.horizon
        value = 0.2 * self.problem.max_current_density
        states = [np.asarray(x_init, float)]
        for _ in range(n_u):
            states.append(np.asarray(self._step(states[-1], value)).ravel())
        slack = np.zeros(2 * N_CONSTRAINTS * n_u)
        return np.r_[np.concatenate(states), np.full(n_u, value), slack]

    def solve(
        self, x_init: npt.NDArray[np.float64], previous_current_density: float = 0.0
    ) -> ControlResult:
        """
        Solve the problem for the present state, warm-started by the last solution.

        Parameters
        ----------
        x_init : numpy.ndarray
            State of the reduced model.
        previous_current_density : float, optional
            Input of the last sample [A.m-2], for the penalty on changes.
        """
        n_x, n_u = self.model.n_states, self.problem.horizon
        guess = self._get_guess(x_init) if self._guess is None else self._guess
        clock = time.perf_counter()
        parameters = np.r_[x_init, previous_current_density]
        result = self._solver(x0=guess, p=parameters, **self._bounds)
        solve_time = time.perf_counter() - clock
        stats = self._solver.stats()

        values = np.asarray(result["x"]).ravel()
        states = values[: n_x * (n_u + 1)].reshape(n_u + 1, n_x)
        inputs = values[n_x * (n_u + 1) : n_x * (n_u + 1) + n_u]
        slack = values[n_x * (n_u + 1) + n_u :].reshape(n_u, -1)
        self._guess = None
        if stats["success"]:
            shifted = [np.r_[a[1:], a[-1:]].ravel() for a in (states, inputs, slack)]
            self._guess = np.concatenate(shifted)
        return ControlResult(
            float(np.clip(inputs[0], 0, self.problem.max_current_density)),
            inputs,
            states,
            bool(stats["success"]),
            stats["return_status"],
            int(stats["iter_count"]),
            solve_time,
        )
