from __future__ import annotations

from pathlib import Path

import casadi
import numpy as np
import numpy.typing as npt
import pybamm

from pylionsimba.exceptions import OptionError
from pylionsimba.models.lionsimba import (
    gradient_on_edges,
    integrated_divergence,
    interpolate_to_edges,
)
from pylionsimba.parameters import CellParameters

# Temperature states are deviations from the reference in units of this value
TEMPERATURE_SCALE = 10.0

OUTPUT_NAMES = (
    "Voltage [V]",
    "State of charge",
    "Cell temperature [K]",
    "Negative electrode surface potential difference at separator interface [V]",
    "Negative particle surface stoichiometry",
    "Positive particle surface stoichiometry",
)


class ReducedModel:
    """
    Single particle model with electrolyte and temperature, for estimation and control.

    The model is an explicit ODE built from the parameters of
    :class:`pylionsimba.LIONSIMBA`. Each electrode has one particle with a quartic
    concentration profile. Porous-electrode theory gives the spread of the reaction,
    and cosine modes describe how the stoichiometry varies through each electrode. All
    states are dimensionless: ``[x, y, q_n, q_p, modes_n, modes_p, c_e / c_e_init, (T -
    T_ref) / 10 K]``. **A positive current
    density charges the cell.**

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`, str or dict, optional
        PyBaMM parameter set.
    electrolyte_pts : tuple of int, optional
        Number of electrolyte volumes in positive electrode, separator and negative
        electrode.
    thermal : str, optional
        "lumped" or "isothermal".
    reaction_modes : int, optional
        Number of modes of the stoichiometry through each electrode.
    """

    def __init__(
        self,
        parameter_values: pybamm.ParameterValues | str | dict = "Torchio2016",
        electrolyte_pts: tuple[int, int, int] = (3, 1, 3),
        thermal: str = "lumped",
        reaction_modes: int = 1,
    ) -> None:
        if thermal not in ("lumped", "isothermal"):
            raise OptionError("thermal must be 'lumped' or 'isothermal'")
        if reaction_modes < 0:
            raise OptionError("reaction_modes must not be negative")
        if min(electrolyte_pts) < 1:
            raise OptionError("every layer needs at least one electrolyte volume")
        self.param = CellParameters(parameter_values)
        if thermal == "lumped":
            self.param.check_thermal_parameters(x_full=False)
        self.electrolyte_pts = tuple(electrolyte_pts)
        self.thermal = thermal
        self.reaction_modes = reaction_modes
        self.n_states = 5 + 2 * reaction_modes + sum(electrolyte_pts)
        self.x = casadi.SX.sym("x", self.n_states)
        self.u = casadi.SX.sym("i_cell")
        self._set_equations()
        self.rhs_function = casadi.Function(
            "rhs", [self.x, self.u], [self.rhs], ["x", "u"], ["dxdt"]
        )
        self.output_function = casadi.Function(
            "outputs", [self.x, self.u], [self.outputs], ["x", "u"], ["y"]
        )
        self._rhs_jacobian = casadi.Function(
            "rhs_jacobian", [self.x, self.u], [casadi.jacobian(self.rhs, self.x)]
        )

    # Equations --------------------------------------------------------------------
    def _set_equations(self):
        param, i_cell = self.param, self.u
        x_n, x_p, q_n, q_p = casadi.vertsplit(self.x[:4])
        n_m = self.reaction_modes
        modes = {"n": self.x[4 : 4 + n_m], "p": self.x[4 + n_m : 4 + 2 * n_m]}
        c_e = self.x[4 + 2 * n_m : -1] * param.c_e_init
        if self.thermal == "isothermal":
            T = casadi.SX(param.T_init)
        else:
            T = param.T_ref + TEMPERATURE_SCALE * self.x[-1]
        negative = self._get_particle(param.n, x_n, q_n, -i_cell, T)
        positive = self._get_particle(param.p, x_p, q_p, i_cell, T)
        slices = self._get_electrolyte_slices()
        means = {key: casadi.sum1(c_e[k]) / c_e[k].numel() for key, k in slices.items()}

        # Electrolyte concentrations of each electrode, ordered from the separator
        local_c_e = {"n": c_e[slices["n"]], "p": c_e[slices["p"]][::-1]}
        losses, dUdT = {}, {}
        for key, electrode, particle in (
            ("n", param.n, negative),
            ("p", param.p, positive),
        ):
            losses[key] = self._get_losses(
                electrode, particle, modes[key], local_c_e[key], T
            )
            dUdT[key] = electrode.dUdT(particle["sto_surf"])
        reaction = {key: loss["reaction"] for key, loss in losses.items()}
        dc_edt, c_e_interface = self._get_electrolyte(c_e, T, reaction)

        log_c_e = {
            key: casadi.sum1(casadi.log(c)) / c.numel() for key, c in local_c_e.items()
        }
        chi = 2 * param.R * T * (1 - param.t_plus) / param.F
        kappa_s = param.s.kappa_e(means["s"], T)
        voltage = (
            positive["U"] + losses["p"]["potential"]
            - negative["U"] - losses["n"]["potential"]
            + chi * (log_c_e["p"] - log_c_e["n"])
            + i_cell * param.s.L / kappa_s
            + i_cell * param.p.L / (3 * param.p.sigma_eff)
            + i_cell * param.n.L / (3 * param.n.sigma_eff)
        )  # fmt: skip
        interface_potential = (
            negative["U"]
            + losses["n"]["potential"]
            + i_cell * param.n.L / (6 * param.n.sigma_eff)
            - chi * (casadi.log(c_e_interface) - log_c_e["n"])
        )

        dTdt = casadi.SX(0)
        if self.thermal == "lumped":
            ocv = param.p.U(x_p, T) - param.n.U(x_n, T)
            heating = i_cell * (voltage - ocv + T * (dUdT["p"] - dUdT["n"]))
            cooling = param.h_total * param.A_cooling * (T - param.T_amb)
            dTdt = (heating * param.A_cc - cooling) / param.heat_capacity
        soc = (x_n - param.x_0) / (param.x_100 - param.x_0)
        self.rhs = casadi.vertcat(
            negative["dstodt"],
            positive["dstodt"],
            negative["dqdt"],
            positive["dqdt"],
            losses["n"]["dmodesdt"],
            losses["p"]["dmodesdt"],
            dc_edt / param.c_e_init,
            dTdt / TEMPERATURE_SCALE,
        )
        self.outputs = casadi.vertcat(
            voltage,
            soc,
            T,
            interface_potential,
            negative["sto_surf"],
            positive["sto_surf"],
        )

    def _get_particle(self, electrode, sto, q, i_reaction, T):
        """Quartic-profile particle with a uniform reaction in the electrode."""
        R, c_max = electrode.R, electrode.c_max
        j = i_reaction / (self.param.F * electrode.a * electrode.L)
        D = electrode.D(sto, T)
        sto_surf = sto + 8 / 35 * q - R * j / (35 * D * c_max)
        return {
            "j": j,
            "D": D,
            "sto_surf": sto_surf,
            "U": electrode.U(sto_surf, T),
            "dstodt": -3 * j / (R * c_max),
            "dqdt": -30 * D / R**2 * q - 22.5 * j / (R * c_max),
        }

    def _get_electrolyte_slices(self):
        n_p, n_s, n_n = self.electrolyte_pts
        return {
            "p": slice(0, n_p),
            "s": slice(n_p, n_p + n_s),
            "n": slice(n_p + n_s, n_p + n_s + n_n),
        }

    def _get_electrolyte(self, c_e, T, reaction):
        param, slices = self.param, self._get_electrolyte_slices()
        domains = (("p", param.p), ("s", param.s), ("n", param.n))
        pts = self.electrolyte_pts
        widths = np.repeat(
            [d.L / n for (_, d), n in zip(domains, pts, strict=True)], pts
        )
        porosity = np.repeat([d.epsilon for _, d in domains], pts)
        D_e = casadi.vertcat(*(d.D_e(c_e[slices[key]], T) for key, d in domains))
        flux = interpolate_to_edges(D_e, widths) * gradient_on_edges(c_e, widths)
        source = (1 - param.t_plus) / param.F
        n_p, n_s, _ = pts
        sources = casadi.vertcat(
            source * param.p.a * reaction["p"][::-1],
            casadi.DM.zeros(n_s),
            source * param.n.a * reaction["n"],
        )
        dc_edt = (integrated_divergence(flux) / widths + sources) / porosity
        # Concentration at the interface between separator and negative electrode
        left, right = n_p + n_s - 1, n_p + n_s
        g_left, g_right = D_e[left] / widths[left], D_e[right] / widths[right]
        interface = (g_left * c_e[left] + g_right * c_e[right]) / (g_left + g_right)
        return dc_edt, interface

    def _get_losses(self, electrode, particle, modes, c_e, T):
        """
        Spread of the reaction through an electrode, and the potential it causes.

        The position ``z`` runs from the separator (0) to the current collector (1).
        The potential is that at the separator, relative to the open-circuit potential.
        """
        F, R = self.param.F, self.param.R
        chi = 2 * R * T * (1 - self.param.t_plus) / F
        log_c_e = casadi.log(c_e)
        c_e = casadi.sum1(c_e) / c_e.numel()
        c_s_surf = particle["sto_surf"] * electrode.c_max
        j0 = electrode.j0(c_e, c_s_surf, T)
        i_reaction = F * particle["j"]
        ratio = i_reaction / (2 * j0)
        eta = 2 * R * T / F * casadi.asinh(ratio)

        # Local resistances of the reaction and of quasi-steady particle diffusion
        kinetic = R * T / (F * j0 * casadi.sqrt(1 + ratio**2))
        sto, T_sym = casadi.SX.sym("sto"), casadi.SX.sym("T")
        slope = casadi.Function(
            "slope", [sto, T_sym], [casadi.jacobian(electrode.U(sto, T_sym), sto)]
        )(particle["sto_surf"], T)
        slope = casadi.fmin(slope, 0)
        diffusive = -slope * electrode.R / (5 * particle["D"] * electrode.c_max * F)
        local = kinetic + diffusive
        ohmic = electrode.a * electrode.L**2 / electrode.kappa_e(c_e, T)

        # Quasi-steady part, i_reaction * nu * cosh(nu * (1 - z)) / sinh(nu)
        nu = casadi.sqrt(ohmic / local)
        potential = eta + i_reaction * (
            casadi.sqrt(ohmic * local) / casadi.tanh(nu) - local
        )
        n = self.electrolyte_pts[0 if electrode is self.param.p else 2]
        edges = np.linspace(0, 1, n + 1)
        integral = casadi.vertcat(*(-casadi.sinh(nu * (1 - z)) for z in edges))
        integral = i_reaction * integral / casadi.sinh(nu)

        # Part driven by differences in stoichiometry, for modes sqrt(2) * cos(k * pi * z)
        dmodesdt = []
        for k in range(1, self.reaction_modes + 1):
            resistance = ohmic / (k * np.pi) ** 2
            weight = np.sqrt(2) * np.sin(k * np.pi * edges) / (k * np.pi)
            diffusion = chi * casadi.dot(log_c_e, np.diff(weight))
            redistribution = (-slope * modes[k - 1] - diffusion) / (local + resistance)
            quasi_steady = np.sqrt(2) * i_reaction * resistance / (local + resistance)
            i_mode = quasi_steady + redistribution
            dmodesdt.append(-3 * i_mode / (F * electrode.R * electrode.c_max))
            potential -= np.sqrt(2) * resistance * redistribution
            integral += weight * redistribution
        return {
            "potential": potential,
            "reaction": n * (integral[1:] - integral[:-1]),
            "dmodesdt": casadi.vertcat(*dmodesdt),
        }

    # Simulation -------------------------------------------------------------------
    def get_initial_state(
        self, soc: float | None = None, T: float | None = None
    ) -> npt.NDArray[np.float64]:
        """
        Rest state.

        Parameters
        ----------
        soc : float, optional
            State of charge between 0 and 1. The default is that of the parameter set.
        T : float, optional
            Temperature [K]. The default is the initial temperature.
        """
        param = self.param
        if soc is None:
            x, y = param.n.c_init / param.n.c_max, param.p.c_init / param.p.c_max
        else:
            x, y = param.get_stoichiometries(soc)
        T = param.T_init if T is None else T
        return self.join_states((x, y), 0, 0, 1, (T - param.T_ref) / TEMPERATURE_SCALE)

    def join_states(
        self,
        stoichiometries: npt.ArrayLike,
        profiles: npt.ArrayLike,
        modes: npt.ArrayLike,
        electrolyte: npt.ArrayLike,
        temperature: float,
    ) -> npt.NDArray[np.float64]:
        """
        Vector with one entry per state. Scalars are repeated over their group.

        Parameters
        ----------
        stoichiometries, profiles : array_like
            Values for the negative and the positive electrode.
        modes, electrolyte : array_like
            Values for the reaction modes and the electrolyte volumes.
        temperature : float
            Value for the temperature.
        """
        sizes = (2, 2, 2 * self.reaction_modes, sum(self.electrolyte_pts), 1)
        groups = (stoichiometries, profiles, modes, electrolyte, temperature)
        return np.concatenate(
            [np.broadcast_to(g, n) for g, n in zip(groups, sizes, strict=True)]
        ).astype(float)

    def get_substeps(self, dt: float, T: float = 330.0) -> int:
        """
        Number of RK4 steps that keeps an interval well inside the stability limit.

        Parameters
        ----------
        dt : float
            Length of the interval [s].
        T : float, optional
            Highest expected temperature [K], where diffusion is fastest.
        """
        jacobian = np.asarray(self._rhs_jacobian(self.get_initial_state(0.5, T), 0))
        fastest = np.abs(np.linalg.eigvals(jacobian).real).max()
        return int(np.ceil(dt * fastest / (0.3 * 2.785)))

    def get_step_function(
        self, dt: float, substeps: int | None = None
    ) -> casadi.Function:
        """
        Fixed-step RK4 map ``(x, u) -> x_next`` with a constant input.

        Parameters
        ----------
        dt : float
            Length of the interval [s].
        substeps : int, optional
            Number of RK4 steps. The default comes from :meth:`get_substeps`.
        """
        substeps = substeps or self.get_substeps(dt)
        h, f = dt / substeps, self.rhs_function
        x = casadi.MX.sym("x", self.n_states)
        u = casadi.MX.sym("i_cell")
        # Calls to functions, not inlined code, keep generated C files small
        k1 = f(x, u)
        k2 = f(x + h / 2 * k1, u)
        k3 = f(x + h / 2 * k2, u)
        k4 = f(x + h * k3, u)
        rk4 = casadi.Function("rk4", [x, u], [x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])
        x_next = x
        for _ in range(substeps):
            x_next = rk4(x_next, u)
        return casadi.Function("step", [x, u], [x_next], ["x", "u"], ["x_next"])

    def simulate(
        self,
        x0: npt.NDArray[np.float64],
        current_density: npt.ArrayLike,
        dt: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Simulate a sequence of constant inputs.

        Parameters
        ----------
        x0 : numpy.ndarray
            Initial state.
        current_density : array_like
            Current density [A.m-2] during every interval.
        dt : float
            Length of every interval [s].

        Returns
        -------
        tuple
            States of shape ``(n + 1, n_states)``, and outputs of shape
            ``(n, len(OUTPUT_NAMES))`` at the start of every interval.
        """
        inputs = np.atleast_1d(np.asarray(current_density, float))
        step = self.get_step_function(dt)
        states = np.empty((inputs.size + 1, self.n_states))
        states[0] = x0
        for k, value in enumerate(inputs):
            states[k + 1] = np.asarray(step(states[k], value)).ravel()
        outputs = self.output_function.map(inputs.size)(states[:-1].T, inputs[None])
        return states, np.asarray(outputs).T

    def export_c(
        self,
        directory: str | Path,
        dt: float,
        substeps: int | None = None,
        real: str = "double",
    ) -> Path:
        """
        Generate C code for the step map, the outputs and their Jacobians.

        The generated code does not allocate dynamic memory.

        Parameters
        ----------
        directory : str or Path
            Folder for ``reduced_model.c`` and ``reduced_model.h``.
        dt : float
            Length of the control interval [s].
        substeps : int, optional
            Number of RK4 steps in the interval.
        real : str, optional
            Floating-point type, "double" or "float".

        Returns
        -------
        Path
            The generated source file.
        """
        if real not in ("double", "float"):
            raise ValueError("real must be 'double' or 'float'")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        step = self.get_step_function(dt, substeps)
        x, u = casadi.MX.sym("x", self.n_states), casadi.MX.sym("i_cell")
        generator = casadi.CodeGenerator(
            "reduced_model.c", {"casadi_real": real, "with_header": True}
        )
        generator.add(step)
        generator.add(self.output_function)
        for name, function in (("step", step), ("outputs", self.output_function)):
            value = function(x, u)
            jacobians = [casadi.jacobian(value, v) for v in (x, u)]
            generator.add(
                casadi.Function(f"{name}_sensitivity", [x, u], [value, *jacobians])
            )
        generator.generate(f"{directory}/")
        return directory / "reduced_model.c"
