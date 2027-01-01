from __future__ import annotations

import time
from pathlib import Path

import casadi
import numpy as np
import numpy.typing as npt

from pylionsimba.control.charging_controller import (
    N_CONSTRAINTS,
    ChargingProblem,
    ControlResult,
)
from pylionsimba.models import ReducedModel


class AcadosChargingController:
    """
    The problem of :class:`ChargingController`, solved by generated acados C code.

    acados and its Python package ``acados_template`` must be installed separately. The
    dynamics are the same RK4 map as in the IPOPT version, so that both solvers work on
    one discrete problem. The Hessian is a Gauss-Newton approximation.

    Parameters
    ----------
    model : :class:`pylionsimba.ReducedModel`
        Prediction model.
    problem : :class:`ChargingProblem`, optional
        Definition of the optimal control problem.
    real_time_iteration : bool, optional
        Whether to take one SQP step per call instead of iterating to convergence.
    code_directory : str or Path, optional
        Folder for the generated code.
    qp_solver : str, optional
        Name of the acados QP solver.
    compile_flags : str, optional
        Compiler flags for the model functions. "-O2" compiles several times slower.
    """

    def __init__(
        self,
        model: ReducedModel,
        problem: ChargingProblem | None = None,
        real_time_iteration: bool = False,
        code_directory: str | Path = "acados_generated_code",
        qp_solver: str = "PARTIAL_CONDENSING_HPIPM",
        compile_flags: str = "-O1",
    ) -> None:
        from acados_template import AcadosOcp, AcadosOcpSolver

        self.model = model
        self.problem = problem = problem or ChargingProblem()
        self.real_time_iteration = real_time_iteration
        directory = Path(code_directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        ocp = AcadosOcp()
        self._set_model(ocp)
        self._set_cost(ocp)
        self._set_constraints(ocp)

        ocp.solver_options.N_horizon = problem.horizon
        ocp.solver_options.tf = problem.horizon * problem.dt
        # The cost is a plain sum, without acados' multiplication by the time step
        ocp.solver_options.cost_scaling = np.ones(problem.horizon + 1)
        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.qp_solver = qp_solver
        ocp.solver_options.qp_solver_iter_max = 200
        if real_time_iteration:
            ocp.solver_options.nlp_solver_type = "SQP_RTI"
        else:
            ocp.solver_options.nlp_solver_type = "SQP"
            ocp.solver_options.nlp_solver_max_iter = 200
            ocp.solver_options.globalization = "MERIT_BACKTRACKING"
            ocp.solver_options.tol = 1e-6
        self._set_code_generation(ocp, directory, compile_flags)
        self.ocp = ocp
        self.solver = AcadosOcpSolver(ocp, verbose=False)
        self._step = model.get_step_function(problem.dt)
        self._is_initialised = False

    @staticmethod
    def _set_code_generation(ocp, directory, compile_flags):
        """Set folders and compiler flags, whose place depends on the acados version."""
        # Removed attributes of acados raise an AttributeError, so hasattr is false
        if hasattr(ocp, "code_export_directory"):
            ocp.code_export_directory = str(directory / "c_generated_code")
            ocp.json_file = str(directory / "acados_ocp.json")
        else:
            ocp.code_gen_options.code_export_directory = str(
                directory / "c_generated_code"
            )
        if hasattr(ocp.solver_options, "ext_fun_compile_flags"):
            ocp.solver_options.ext_fun_compile_flags = compile_flags
        else:
            ocp.code_gen_options.ext_fun_compile_flags = compile_flags

    def _set_model(self, ocp):
        """Reduced model with the previous input as an extra state."""
        model, problem = self.model, self.problem
        state = casadi.MX.sym("x", model.n_states)
        u_previous = casadi.MX.sym("u_previous")
        u = casadi.MX.sym("i_cell")
        limits = casadi.Function(
            "limits",
            [model.x, model.u],
            [problem.get_constraints(model, model.x, model.u)],
        )
        ocp.model.name = f"reduced_model_{'rti' if self.real_time_iteration else 'sqp'}"
        ocp.model.x, ocp.model.u = casadi.vertcat(state, u_previous), u
        step = model.get_step_function(problem.dt)
        ocp.model.disc_dyn_expr = casadi.vertcat(step(state, u), u)
        # The limits at the end of an interval are set at the start of the next one
        ocp.model.con_h_expr_0 = limits(state, u)
        ocp.model.con_h_expr = casadi.vertcat(
            limits(state, u), limits(state, u_previous)
        )
        ocp.model.con_h_expr_e = limits(state, u_previous)

        error = problem.get_soc_error(model, state)
        ocp.model.cost_y_expr = casadi.vertcat(
            error,
            u / problem.max_current_density,
            (u - u_previous) / problem.max_current_density,
        )
        ocp.model.cost_y_expr_0 = ocp.model.cost_y_expr
        ocp.model.cost_y_expr_e = error

    def _set_cost(self, ocp):
        problem, cost = self.problem, ocp.cost
        # acados multiplies least-squares terms by one half
        weights = 2 * np.diag(
            [problem.soc_weight, problem.input_weight, problem.rate_weight]
        )
        cost.cost_type_0 = cost.cost_type = cost.cost_type_e = "NONLINEAR_LS"
        cost.W_0 = cost.W = weights
        cost.W_e = np.array([[2 * problem.terminal_weight]])
        cost.yref_0 = cost.yref = np.zeros(3)
        cost.yref_e = np.zeros(1)

    def _set_constraints(self, ocp):
        problem, constraints, cost = self.problem, ocp.constraints, ocp.cost
        for suffix, n_limits in (
            ("_0", N_CONSTRAINTS),
            ("", 2 * N_CONSTRAINTS),
            ("_e", N_CONSTRAINTS),
        ):
            penalty = np.full(n_limits, 2 * problem.slack_weight)
            setattr(constraints, f"lh{suffix}", np.full(n_limits, -1e10))
            setattr(constraints, f"uh{suffix}", np.zeros(n_limits))
            setattr(constraints, f"idxsh{suffix}", np.arange(n_limits))
            for side in ("l", "u"):
                setattr(cost, f"Z{side}{suffix}", penalty)
                setattr(cost, f"z{side}{suffix}", np.zeros(n_limits))
        constraints.idxbu = np.array([0])
        constraints.lbu = np.array([0.0])
        constraints.ubu = np.array([problem.max_current_density])
        lower, upper = problem.get_state_bounds(self.model)
        constraints.idxbx = constraints.idxbx_e = np.arange(self.model.n_states)
        constraints.lbx = constraints.lbx_e = lower
        constraints.ubx = constraints.ubx_e = upper
        constraints.x0 = np.r_[self.model.get_initial_state(), 0.0]

    def _initialise(self, x_init):
        value, x = 0.2 * self.problem.max_current_density, np.asarray(x_init, float)
        for k in range(self.problem.horizon):
            self.solver.set(k, "x", np.r_[x, value])
            self.solver.set(k, "u", np.array([value]))
            x = np.asarray(self._step(x, value)).ravel()
        self.solver.set(self.problem.horizon, "x", np.r_[x, value])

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
        horizon = self.problem.horizon
        if not self._is_initialised:
            self._initialise(x_init)
        for bound in ("lbx", "ubx"):
            self.solver.set(0, bound, np.r_[x_init, previous_current_density])
        clock = time.perf_counter()
        status = self.solver.solve()
        solve_time = time.perf_counter() - clock
        states = np.array([self.solver.get(k, "x") for k in range(horizon + 1)])
        inputs = np.array([self.solver.get(k, "u")[0] for k in range(horizon)])
        # Shift the trajectories by one interval for the next call
        self._is_initialised = status == 0 and bool(np.all(np.isfinite(states)))
        if self._is_initialised:
            for k in range(horizon):
                self.solver.set(k, "x", states[k + 1])
                self.solver.set(k, "u", inputs[min(k + 1, horizon - 1), None])
        return ControlResult(
            float(np.clip(inputs[0], 0, self.problem.max_current_density)),
            inputs,
            states[:, :-1],
            status == 0,
            f"acados status {status}",
            int(np.sum(self.solver.get_stats("sqp_iter"))),
            solve_time,
        )
