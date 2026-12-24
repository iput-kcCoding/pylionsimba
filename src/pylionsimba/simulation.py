from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import casadi
import numpy as np
import numpy.typing as npt
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from pylionsimba.exceptions import ModelError, SolverError
from pylionsimba.logger import logger
from pylionsimba.models import LIONSIMBA, SeriesPack
from pylionsimba.solution import Solution, State

FINAL_TIME = "final time"
SOLVER_FAILURE = "solver failure"

# Number of logging intervals covered by one call to the integrator
WINDOW = 50

# Events trigger below this value, so that round-off at a limit does not count
EVENT_TOLERANCE = -1e-9


@dataclass
class PiecewiseConstant:
    """
    Input that holds ``values[k]`` for ``durations[k]`` seconds.

    Parameters
    ----------
    durations : sequence of float
        Duration of every step [s].
    values : sequence of float
        Applied value during every step.
    """

    durations: Sequence[float]
    values: Sequence[float]

    def __post_init__(self) -> None:
        if len(self.durations) != len(self.values) or len(self.values) == 0:
            raise ValueError("durations and values must have the same non-zero length")
        if min(self.durations) <= 0:
            raise ValueError("durations must be positive")


ControlInput: TypeAlias = float | PiecewiseConstant | Callable


class Simulation:
    """
    Solve a LIONSIMBA cell or pack model with SUNDIALS IDAS.

    Integrators are compiled once per type of control, so reuse the object for
    repeated solves.

    Parameters
    ----------
    model : :class:`pylionsimba.LIONSIMBA` or :class:`pylionsimba.SeriesPack`
        Model to solve.
    rtol, atol : float, optional
        Relative tolerance, and absolute tolerance of the scaled states.
    """

    def __init__(
        self, model: LIONSIMBA | SeriesPack, rtol: float = 1e-6, atol: float = 1e-6
    ) -> None:
        self.model = model
        self.solver_options = {
            "reltol": rtol,
            "abstol": atol,
            "max_num_steps": 20000,
            # Newton already provides consistent algebraic states
            "calc_ic": False,
            "disable_internal_warnings": True,
            "show_eval_warnings": False,
        }
        self._problems: dict = {}

    def solve(
        self,
        t_end: float,
        *,
        current_density: ControlInput | None = None,
        power_density: ControlInput | None = None,
        voltage: ControlInput | None = None,
        initial_state: State | None = None,
        t_start: float = 0.0,
        dt: float = 1.0,
        check_events: bool = True,
    ) -> Solution:
        """
        Integrate the model under one kind of control.

        Parameters
        ----------
        t_end : float
            Final time [s].
        current_density : float, :class:`PiecewiseConstant` or callable, optional
            Applied current density [A.m-2], positive on charge. A callable takes the
            time and the terminal voltage, must use CasADi-compatible operations and
            must be continuous in time.
        power_density : float, :class:`PiecewiseConstant` or callable, optional
            Applied power density of each cell [W.m-2], positive on charge.
        voltage : float, :class:`PiecewiseConstant` or callable, optional
            Applied voltage [V].
        initial_state : :class:`State`, optional
            Starting point. The default is the rest state of the parameter set.
        t_start : float, optional
            Initial time [s].
        dt : float, optional
            Interval between saved points [s]. The solver chooses its own steps.
        check_events : bool, optional
            Whether to stop when one of the model's events triggers.

        Returns
        -------
        :class:`Solution`
        """
        controls = {
            "current": current_density,
            "power": power_density,
            "voltage": voltage,
        }
        controls = {
            mode: value for mode, value in controls.items() if value is not None
        }
        if len(controls) != 1:
            raise ModelError(
                "give exactly one of current_density, power_density and voltage"
            )
        if not (t_end > t_start and dt > 0):
            raise ValueError("t_end must exceed t_start and dt must be positive")
        ((mode, control),) = controls.items()
        problem = self._get_problem(mode, control if callable(control) else None)
        x, z = self._get_initial_state(initial_state)

        clock = time.perf_counter()
        t_parts, x_parts, z_parts = [], [], []
        termination = FINAL_TIME
        for start, end, value in self._get_segments(control, t_start, t_end):
            z = problem.get_consistent_state(x, z, start, value)
            t, xs, zs, termination = problem.integrate(
                start, end, value, x, z, dt, check_events
            )
            first = 1 if t_parts else 0
            t_parts.append(t[first:])
            x_parts.append(xs[first:])
            z_parts.append(zs[first:])
            x, z = xs[-1], zs[-1]
            if termination != FINAL_TIME:
                break
        solve_time = time.perf_counter() - clock
        logger.info("Finished after %.3f s, %s", solve_time, termination)
        return Solution(
            self.model,
            problem.variables,
            np.concatenate(t_parts),
            np.concatenate(x_parts),
            np.concatenate(z_parts),
            termination,
            solve_time,
        )

    def _get_initial_state(self, state):
        if state is None:
            return self.model.x0, self.model.z0
        x, z = np.asarray(state.x, float), np.asarray(state.z, float)
        if x.shape != self.model.x0.shape or z.shape != self.model.z0.shape:
            raise ModelError("the initial state does not have the size of the model")
        return x, z

    @staticmethod
    def _get_segments(control, t_start, t_end):
        if isinstance(control, PiecewiseConstant):
            edges = t_start + np.r_[0, np.cumsum(control.durations)]
            steps = zip(edges[:-1], edges[1:], control.values, strict=True)
            return [(a, min(b, t_end), float(u)) for a, b, u in steps if a < t_end]
        if callable(control):
            return [(t_start, t_end, 0.0)]
        if not np.isfinite(control):
            raise ValueError("the applied control must be finite")
        return [(t_start, t_end, float(control))]

    def _get_problem(self, mode, law):
        key = (mode, law)
        if key not in self._problems:
            self._problems[key] = _ControlledProblem(
                self.model, mode, law, self.solver_options
            )
        return self._problems[key]


class _ControlledProblem:
    """
    Compiled functions for one model under one type of control.
    """

    def __init__(self, model, mode, law, solver_options):
        t, u = casadi.SX.sym("t"), casadi.SX.sym("u")

        def control_residual(i_cell, cell_voltage):
            # The applied value may depend on the voltage of the whole pack
            target = u if law is None else law(t, pack_voltage)
            if mode == "current":
                return i_cell - target
            if mode == "power":
                return i_cell - target / cell_voltage
            return cell_voltage - target

        pack_voltage = model.variables["Voltage [V]"]
        model.build(mode, control_residual)
        x, z = model.x, model.z
        rhs = casadi.vertcat(*model.rhs_in_order())
        algebraic = model.concatenate(model.algebraic)

        self.z_guess = model.z0
        self.x_scale, self.z_scale = model.x_scale, model.z_scale
        self.residual_scale = model.algebraic_scale
        self.algebraic = casadi.Function("algebraic", [z, x, t, u], [algebraic])
        self.jacobian = casadi.Function(
            "algebraic_jacobian", [z, x, t, u], [casadi.jacobian(algebraic, z)]
        )
        self.variables = {
            name: casadi.Function("variable", [x, z], [casadi.densify(expression)])
            for name, expression in model.variables.items()
        }
        self.event_names = list(model.events)
        self.events = casadi.Function(
            "events", [x, z], [casadi.vertcat(*model.events.values())]
        )
        self.integrators = self._get_integrators(
            x, z, t, u, rhs, algebraic, solver_options
        )
        # Leave the model in its default state for later use
        model.build()

    def _get_integrators(self, x, z, t, u, rhs, algebraic, options):
        """Integrators in scaled variables and in time relative to ``dt``."""
        t_0, dt, tau = casadi.SX.sym("t_0"), casadi.SX.sym("dt"), casadi.SX.sym("tau")
        x_scaled = casadi.SX.sym("x", x.shape[0])
        z_scaled = casadi.SX.sym("z", z.shape[0])
        rhs, algebraic = casadi.substitute(
            [rhs, algebraic],
            [x, z, t],
            [x_scaled * self.x_scale, z_scaled * self.z_scale, t_0 + dt * tau],
        )
        dae = {
            "x": x_scaled,
            "z": z_scaled,
            "t": tau,
            "p": casadi.vertcat(t_0, dt, u),
            "ode": dt * rhs / self.x_scale,
            "alg": algebraic / self.residual_scale,
        }
        return {
            steps: casadi.integrator(
                "idas", "idas", dae, 0, np.arange(1.0, steps + 1), options
            )
            for steps in (1, WINDOW)
        }

    # Initialisation ---------------------------------------------------------------
    def get_consistent_state(self, x, z, t, u):
        """Solve the algebraic equations for a given differential state."""
        solution = self._newton(x, z, t, u)
        if solution is not None:
            return solution
        logger.debug("Newton failed at t = %g s, ramping the applied control", t)
        for guess in (z, self.z_guess):
            solution = guess
            for fraction in np.linspace(0.05, 1, 20):
                solution = self._newton(x, solution, t, fraction * u)
                if solution is None:
                    break
            if solution is not None:
                return solution
        raise SolverError(
            f"no consistent algebraic state was found at t = {t:g} s, the applied "
            "control is probably out of reach"
        )

    def _newton(
        self, x, z, t, u, tolerance: float = 1e-9, max_iterations: int = 60
    ) -> npt.NDArray[np.float64] | None:
        """Newton iteration with the affine-invariant natural monotonicity test."""
        row_scale, column_scale = 1 / self.residual_scale, self.z_scale

        def get_residual(z):
            return row_scale * np.asarray(self.algebraic(z, x, t, u)).ravel()

        z = np.asarray(z, float)
        residual = get_residual(z)
        for _ in range(max_iterations):
            if not np.all(np.isfinite(residual)):
                return None
            jacobian = self.jacobian(z, x, t, u).sparse().tocsc()
            jacobian = (diags(row_scale) @ jacobian @ diags(column_scale)).tocsc()
            try:
                factors = splu(jacobian)
            except (RuntimeError, ValueError):
                return None
            step = -factors.solve(residual)
            size = np.abs(step).max()
            damping = 1.0
            while True:
                z_new = z + damping * column_scale * step
                residual_new = get_residual(z_new)
                if np.all(np.isfinite(residual_new)):
                    next_size = np.abs(factors.solve(residual_new)).max()
                    if next_size <= (1 - damping / 4) * size + 1e-12:
                        break
                damping /= 2
                if damping < 1e-4:
                    return None
            z, residual = z_new, residual_new
            if damping * size < tolerance:
                return z
        return None

    # Integration ------------------------------------------------------------------
    def _advance(self, steps, x, z, t, dt, u):
        """Take ``steps`` logging intervals. Returns None if the solver fails."""
        try:
            result = self.integrators[steps](
                x0=x / self.x_scale, z0=z / self.z_scale, p=[t, dt, u]
            )
        except RuntimeError as error:
            logger.debug("IDAS failed after t = %g s: %s", t, error)
            return None
        xs = np.asarray(result["xf"]).T * self.x_scale
        zs = np.asarray(result["zf"]).T * self.z_scale
        if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(zs))):
            return None
        return xs, zs

    def _advance_with_retries(self, x, z, t, dt, u):
        for _ in range(8):
            result = self._advance(1, x, z, t, dt, u)
            if result is not None:
                return dt, result
            dt /= 4
        return dt, None

    def integrate(self, t, t_end, u, x, z, dt, check_events):
        """Integrate over one segment and stop at the first event."""
        ts, xs, zs = [np.array([t])], [x[None]], [z[None]]
        tolerance = 1e-9 * max(1.0, abs(t_end))
        termination = FINAL_TIME
        if check_events and (name := self._get_triggered_event(x, z)) is not None:
            t_end, termination = t, name

        single_steps = 0
        while t_end - t > tolerance:
            result, steps, step = None, WINDOW, dt
            if t_end - t > 1.5 * dt and single_steps == 0:
                # Points beyond t_end are discarded below
                result = self._advance(WINDOW, x, z, t, dt, u)
                if result is None:
                    single_steps = WINDOW
            if result is None:
                steps, single_steps = 1, max(single_steps - 1, 0)
                step, result = self._advance_with_retries(
                    x, z, t, min(dt, t_end - t), u
                )
            if result is None:
                logger.warning("The solver failed at t = %g s", t)
                termination = SOLVER_FAILURE
                break
            t_new = t + step * np.arange(1, steps + 1)
            keep = int(np.count_nonzero(t_new <= t_end + tolerance))
            t_new, x_new, z_new = t_new[:keep], result[0][:keep], result[1][:keep]

            if check_events:
                values = np.asarray(self.events.map(keep)(x_new.T, z_new.T))
                hits = np.flatnonzero((values < EVENT_TOLERANCE).any(axis=0))
                if hits.size > 0:
                    k = hits[0]
                    if k > 0:
                        t, x, z = t_new[k - 1], x_new[k - 1], z_new[k - 1]
                    index = int(np.argmin(values[:, k]))
                    after = (t_new[k], x_new[k], z_new[k])
                    t_event, x_event, z_event = self._locate_event(
                        index, x, z, t, u, after
                    )
                    ts += [t_new[:k], np.array([t_event])]
                    xs += [x_new[:k], x_event[None]]
                    zs += [z_new[:k], z_event[None]]
                    termination = self.event_names[index]
                    break
            ts.append(t_new)
            xs.append(x_new)
            zs.append(z_new)
            t, x, z = t_new[-1], x_new[-1], z_new[-1]
        return np.concatenate(ts), np.concatenate(xs), np.concatenate(zs), termination

    def _get_triggered_event(self, x, z):
        values = np.asarray(self.events(x, z)).ravel()
        if values.size == 0 or values.min() >= EVENT_TOLERANCE:
            return None
        return self.event_names[int(np.argmin(values))]

    def _locate_event(self, index, x, z, t, u, after):
        """Bracket the event time and return a state just after it."""
        t_low, value_low = t, float(self.events(x, z)[index])
        value_high = float(self.events(after[1], after[2])[index])
        for _ in range(8):
            t_high = after[0]
            if value_high > -1e-7 or value_low <= value_high:
                break
            fraction = value_low / (value_low - value_high)
            # Aim slightly beyond the linear estimate to close the bracket from above
            t_new = t_low + min(1.0, fraction + 1e-3) * (t_high - t_low)
            result = self._advance(1, x, z, t, t_new - t, u) if t_new > t else None
            if result is None:
                break
            state = result[0][0], result[1][0]
            value = float(self.events(*state)[index])
            if value < EVENT_TOLERANCE:
                after, value_high = (t_new, *state), value
            else:
                t_low, value_low = t_new, value
        return after
