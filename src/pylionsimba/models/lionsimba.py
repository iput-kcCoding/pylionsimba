from __future__ import annotations

from collections.abc import Callable

import casadi
import numpy as np
import pybamm

from pylionsimba.exceptions import ModelError, OptionError
from pylionsimba.logger import logger
from pylionsimba.models.base_model import BaseModel
from pylionsimba.parameters import CellParameters
from pylionsimba.spatial_methods import (
    get_chebyshev_gradient_matrix,
    get_neumann_laplacian_matrix,
    get_ninth_order_gradient_matrix,
    get_spherical_average_weights,
)

ELECTRODES = ("positive", "negative")
OPERATING_MODES = ("current", "power", "voltage")

POSSIBLE_OPTIONS = {
    "thermal": ["x-full", "lumped", "lumped with entropic heat", "isothermal"],
    "particle": ["quadratic profile", "quartic profile", "Fickian diffusion"],
    "particle mesh": ["uniform", "Chebyshev"],
    "SEI": ["none", "tafel"],
    "edge values": ["centroid", "extrapolated"],
    "MATLAB quirks": ["true", "false"],
}
DEFAULT_VAR_PTS = {
    "x_cp": 10,
    "x_p": 10,
    "x_s": 10,
    "x_n": 10,
    "x_cn": 10,
    "r_p": 10,
    "r_n": 10,
}


def harmonic_mean(left, right, weight):
    """Harmonic mean of neighbouring cells, ``weight`` being the share of the left."""
    return left * right / (weight * right + (1 - weight) * left)


def interpolate_to_edges(values, widths):
    """Harmonic mean of cell-centred values on the interior edges of a mesh."""
    weight = widths[:-1] / (widths[:-1] + widths[1:])
    return harmonic_mean(values[:-1], values[1:], weight)


def gradient_on_edges(values, widths):
    """Two-point gradient on the interior edges of a mesh."""
    return (values[1:] - values[:-1]) / ((widths[:-1] + widths[1:]) / 2)


def integrated_divergence(edge_flux, left=0, right=0):
    """Flux difference over each cell for given fluxes through the outer edges."""
    flux = casadi.vertcat(left, edge_flux, right)
    return flux[1:] - flux[:-1]


class LIONSIMBA(BaseModel):
    """
    Finite-volume Doyle-Fuller-Newman model of the LIONSIMBA toolbox.

    The through-cell coordinate runs from the positive to the negative current
    collector and **a positive current density charges the cell**. Both conventions
    are those of the MATLAB toolbox and opposite to those of PyBaMM. Boundary
    conditions are part of the finite-volume balances in ``rhs`` and ``algebraic``.

    Parameters
    ----------
    options : dict, optional
        Model options. The first value listed is the default.

        * "thermal": "x-full", "lumped", "lumped with entropic heat", "isothermal"
        * "particle": "quadratic profile", "quartic profile", "Fickian diffusion"
        * "particle mesh": "uniform", "Chebyshev"
        * "SEI": "none", "tafel"
        * "edge values": "centroid", "extrapolated"
        * "MATLAB quirks": "true" keeps the defects of the original equations, which
          are listed in ``docs/porting_notes.md``; "false" corrects them.
    parameter_values : :class:`pybamm.ParameterValues`, str or dict, optional
        PyBaMM parameter set. The default is "Torchio2016", or
        "Torchio2016_isothermal" for the isothermal option.
    var_pts : dict, optional
        Number of nodes, keyed by "x_cp", "x_p", "x_s", "x_n", "x_cn", "r_p", "r_n".
    name : str, optional
        The name of the model.

    References
    ----------
    .. [1] M. Torchio et al. LIONSIMBA: A Matlab framework based on a finite volume
           model suitable for Li-ion battery design, simulation, and control. Journal
           of The Electrochemical Society, 163(7):A1192-A1205, 2016.
    """

    def __init__(
        self,
        options: dict[str, str] | None = None,
        parameter_values: pybamm.ParameterValues | str | dict | None = None,
        var_pts: dict[str, int] | None = None,
        name: str = "LIONSIMBA",
    ) -> None:
        super().__init__(name)
        self.options = self._get_options(options or {})
        if parameter_values is None:
            isothermal = self.options["thermal"] == "isothermal"
            parameter_values = "Torchio2016_isothermal" if isothermal else "Torchio2016"
        self.param = CellParameters(parameter_values)
        self.var_pts = self._get_var_pts(var_pts or {})
        if self.options["SEI"] != "none" and np.isnan(self.param.U_sei):
            raise OptionError("the parameter set has no values for the SEI model")

        if self.options["thermal"] != "isothermal":
            self.param.check_thermal_parameters(self.options["thermal"] == "x-full")

        self._set_mesh()
        self._set_states()
        self._set_initial_conditions()
        self.build()

    # Set-up -----------------------------------------------------------------------
    @staticmethod
    def _get_options(options):
        for key, value in options.items():
            if key not in POSSIBLE_OPTIONS:
                raise OptionError(
                    f"unknown option '{key}', choose from {list(POSSIBLE_OPTIONS)}"
                )
            if value not in POSSIBLE_OPTIONS[key]:
                raise OptionError(
                    f"'{value}' is not valid for option '{key}', choose from "
                    f"{POSSIBLE_OPTIONS[key]}"
                )
        defaults = {key: values[0] for key, values in POSSIBLE_OPTIONS.items()}
        return {**defaults, **options}

    def _get_var_pts(self, var_pts):
        unknown = set(var_pts) - set(DEFAULT_VAR_PTS)
        if unknown:
            raise OptionError(f"unknown mesh variables {sorted(unknown)}")
        var_pts = {**DEFAULT_VAR_PTS, **var_pts}
        if min(var_pts[key] for key in ("x_cp", "x_p", "x_s", "x_n", "x_cn")) < 3:
            raise OptionError("every layer needs at least 3 nodes")
        if self.options["particle"] == "Fickian diffusion":
            minimum = 10 if self.options["particle mesh"] == "uniform" else 4
            if min(var_pts["r_p"], var_pts["r_n"]) < minimum:
                raise OptionError(f"particles need at least {minimum} radial nodes")
        else:
            var_pts["r_p"] = var_pts["r_n"] = 1
        return var_pts

    @property
    def _has_quirks(self):
        return self.options["MATLAB quirks"] == "true"

    def _set_mesh(self):
        pts, param = self.var_pts, self.param
        n_p, n_s, n_n = pts["x_p"], pts["x_s"], pts["x_n"]
        self.dx = {
            "positive": param.p.L / n_p,
            "separator": param.s.L / n_s,
            "negative": param.n.L / n_n,
        }
        self.slices = {
            "positive": slice(0, n_p),
            "separator": slice(n_p, n_p + n_s),
            "negative": slice(n_p + n_s, n_p + n_s + n_n),
        }
        # Electrode variables are stacked as [positive, negative]
        self.electrode_slices = {
            "positive": slice(0, n_p),
            "negative": slice(n_p, n_p + n_n),
        }
        n_particles = n_p * pts["r_p"]
        self.particle_slices = {
            "positive": slice(0, n_particles),
            "negative": slice(n_particles, n_particles + n_n * pts["r_n"]),
        }
        self.radial_pts = {"positive": pts["r_p"], "negative": pts["r_n"]}
        self.electrode_param = {"positive": param.p, "negative": param.n}
        self.widths = np.concatenate(
            [
                np.full(n_p, self.dx["positive"]),
                np.full(n_s, self.dx["separator"]),
                np.full(n_n, self.dx["negative"]),
            ]
        )

    def _set_states(self):
        pts = self.var_pts
        n_p, n_n = pts["x_p"], pts["x_n"]
        n_x = n_p + pts["x_s"] + n_n
        n_r = n_p * pts["r_p"] + n_n * pts["r_n"]
        self.states = {
            name: casadi.SX.sym(symbol, size)
            for name, symbol, size in (
                ("Electrolyte concentration [mol.m-3]", "c_e", n_x),
                ("Particle concentration [mol.m-3]", "c_s", n_r),
                ("Cell temperature [K]", "T", pts["x_cp"] + n_x + pts["x_cn"]),
                ("SEI film growth [m]", "L_sei", n_n),
                ("Average particle concentration flux [mol.m-4]", "q", n_p + n_n),
            )
        }
        self.algebraic_states = {
            name: casadi.SX.sym(symbol, size)
            for name, symbol, size in (
                ("Intercalation flux [mol.m-2.s-1]", "j", n_p + n_n),
                ("Electrode potential [V]", "phi_s", n_p + n_n),
                ("Electrolyte potential [V]", "phi_e", n_x),
                ("SEI flux [mol.m-2.s-1]", "j_sei", n_n),
                ("Current density [A.m-2]", "i_cell", 1),
            )
        }

    def _set_initial_conditions(self):
        param = self.param
        n_p, n_n = self.var_pts["x_p"], self.var_pts["x_n"]
        x_init = param.n.c_init / param.n.c_max
        y_init = param.p.c_init / param.p.c_max
        U_p = float(casadi.DM(param.p.U(casadi.DM(y_init), param.T_init)))
        U_n = float(casadi.DM(param.n.U(casadi.DM(x_init), param.T_init)))
        sizes = {
            name: symbol.shape[0]
            for name, symbol in {**self.states, **self.algebraic_states}.items()
        }
        values = {
            "Electrolyte concentration [mol.m-3]": param.c_e_init,
            "Cell temperature [K]": param.T_init,
        }
        self.initial_conditions = {
            name: np.full(size, float(values.get(name, 0.0)))
            for name, size in sizes.items()
        }
        self.initial_conditions["Particle concentration [mol.m-3]"] = np.concatenate(
            [
                np.full(n_p * self.var_pts["r_p"], param.p.c_init),
                np.full(n_n * self.var_pts["r_n"], param.n.c_init),
            ]
        )
        self.initial_conditions["Electrode potential [V]"] = np.concatenate(
            [np.full(n_p, U_p), np.full(n_n, U_n)]
        )
        magnitudes = {
            "Electrolyte concentration [mol.m-3]": param.c_e_init,
            "Particle concentration [mol.m-3]": param.n.c_max,
            "Cell temperature [K]": 1.0,
            "SEI film growth [m]": 1e-10,
            "Average particle concentration flux [mol.m-4]": param.n.c_max / param.n.R,
            "Intercalation flux [mol.m-2.s-1]": 1e-5,
            "Electrode potential [V]": 1.0,
            "Electrolyte potential [V]": 1.0,
            "SEI flux [mol.m-2.s-1]": 1e-10,
            "Current density [A.m-2]": 10.0,
        }
        self.scales = {name: np.full(sizes[name], magnitudes[name]) for name in sizes}

    # Equations --------------------------------------------------------------------
    def build(
        self,
        operating_mode: str = "current",
        control_residual: Callable[[casadi.SX, casadi.SX], casadi.SX] | None = None,
        surface_heat_fluxes: tuple[casadi.SX | None, casadi.SX | None] = (None, None),
    ) -> LIONSIMBA:
        """
        Assemble ``rhs``, ``algebraic``, ``variables`` and ``events``.

        Parameters
        ----------
        operating_mode : str, optional
            "current", "power" or "voltage".
        control_residual : callable, optional
            Function of current density and voltage that is zero when the control is
            met. The default is a cell at rest.
        surface_heat_fluxes : tuple, optional
            Heat fluxes [W.m-2] into the positive and negative current collector.
            ``None`` stands for convection to the ambient.
        """
        if operating_mode not in OPERATING_MODES:
            raise ModelError(f"operating mode must be one of {OPERATING_MODES}")
        self.operating_mode = operating_mode
        self.rhs, self.algebraic, self.variables, self.events = {}, {}, {}, {}
        self._set_fundamental_variables()
        self._set_reaction()
        self._set_particle()
        self._set_electrode_potential()
        self._set_electrolyte()
        self._set_heat_sources()
        self._set_thermal(surface_heat_fluxes)
        self._set_control(control_residual)
        self._set_events()
        return self

    def _set_fundamental_variables(self):
        states = {**self.states, **self.algebraic_states}
        self.variables.update(states)
        self.c_e = states["Electrolyte concentration [mol.m-3]"]
        self.c_s = states["Particle concentration [mol.m-3]"]
        self.T = states["Cell temperature [K]"]
        self.L_sei = states["SEI film growth [m]"]
        self.q = states["Average particle concentration flux [mol.m-4]"]
        self.j = states["Intercalation flux [mol.m-2.s-1]"]
        self.phi_s = states["Electrode potential [V]"]
        self.phi_e = states["Electrolyte potential [V]"]
        self.j_sei = states["SEI flux [mol.m-2.s-1]"]
        self.i_cell = states["Current density [A.m-2]"]

        offset = self.var_pts["x_cp"]
        self.T_cell = self.T[offset : offset + self.widths.size]
        self.voltage = self._get_collector_difference(self.phi_s)
        self.variables["Voltage [V]"] = self.voltage
        self.variables["State of charge"] = self._get_state_of_charge()

    def _get_collector_difference(self, values, extrapolate=None):
        """Difference between the values at the two current collectors."""
        if extrapolate is None:
            extrapolate = self.options["edge values"] == "extrapolated"
        if extrapolate:
            positive = 1.5 * values[0] - 0.5 * values[1]
            negative = 1.5 * values[-1] - 0.5 * values[-2]
            return positive - negative
        return values[0] - values[-1]

    def _get_state_of_charge(self):
        c_s_n = self.c_s[self.particle_slices["negative"]]
        n_r = self.radial_pts["negative"]
        if n_r > 1:
            # LIONSIMBA gives every radial node the same weight
            weights = np.full(n_r, 1 / n_r)
            if not self._has_quirks:
                weights = get_spherical_average_weights(
                    n_r, self.options["particle mesh"]
                )
            profiles = casadi.reshape(c_s_n, n_r, self.var_pts["x_n"])
            c_s_n = casadi.mtimes(casadi.DM(weights).T, profiles).T
        param = self.param
        sto = casadi.sum1(c_s_n) / self.var_pts["x_n"] / param.n.c_max
        return (sto - param.x_0) / (param.x_100 - param.x_0)

    def _get_surface_concentration(self, electrode):
        n_r = self.radial_pts[electrode]
        param = self.electrode_param[electrode]
        c_s = self.c_s[self.particle_slices[electrode]]
        if self.options["particle"] == "Fickian diffusion":
            return casadi.reshape(c_s, n_r, -1)[n_r - 1, :].T
        j = self.j[self.electrode_slices[electrode]]
        D = self.D_s[electrode]
        if self.options["particle"] == "quadratic profile":
            return c_s - param.R / (5 * D) * j
        q = self.q[self.electrode_slices[electrode]]
        return c_s + param.R / (35 * D) * (-j + 8 * D * q)

    def _set_reaction(self):
        """Butler-Volmer kinetics and the side reaction of the ageing model."""
        param = self.param
        F, R = param.F, param.R
        n_p, n_n = self.var_pts["x_p"], self.var_pts["x_n"]
        self.T_electrode = {k: self.T_cell[self.slices[k]] for k in ELECTRODES}
        self.D_s, self.c_s_surf, self.U, self.dUdT, self.eta = {}, {}, {}, {}, {}
        j_sei = casadi.vertcat(casadi.DM.zeros(n_p), self.j_sei)
        self.j_total = self.j + j_sei
        eta_reaction, flux = {}, {}
        for k in ELECTRODES:
            electrode, T = self.electrode_param[k], self.T_electrode[k]
            nodes = self.electrode_slices[k]
            self.D_s[k] = self._get_particle_diffusivity(k, T)
            self.c_s_surf[k] = self._get_surface_concentration(k)
            sto_surf = self.c_s_surf[k] / electrode.c_max
            self.U[k] = electrode.U(sto_surf, T)
            self.dUdT[k] = electrode.dUdT(sto_surf)
            potential = self.phi_s[nodes] - self.phi_e[self.slices[k]]
            self.eta[k] = eta_reaction[k] = potential - self.U[k]
            if k == "negative" and self.options["SEI"] != "none":
                resistance = param.R_sei_init + self.L_sei / param.kappa_sei
                film_drop = F * self.j_total[nodes] * resistance
                eta_reaction[k] = self.eta[k] - film_drop
                eta_sei = potential - param.U_sei - film_drop
            j0 = electrode.j0(self.c_e[self.slices[k]], self.c_s_surf[k], T) / F
            flux[k] = 2 * j0 * casadi.sinh(0.5 * F / (R * T) * eta_reaction[k])

        # The side reaction is only active on charge
        self.j_sei_law = casadi.DM.zeros(n_n)
        if self.options["SEI"] != "none":
            ratio = casadi.fmax(self.i_cell, 0) / param.i_sei_ref
            exponent = -0.5 * F / (R * self.T_electrode["negative"]) * eta_sei
            law = -param.j0_sei / F * ratio**param.sei_exponent * casadi.exp(exponent)
            self.j_sei_law = casadi.if_else(self.i_cell >= 0, law, 0)
        # MATLAB uses this explicit law in the concentration and heat balances
        self.j_heat = self.j + casadi.vertcat(casadi.DM.zeros(n_p), self.j_sei_law)

        self.rhs["SEI film growth [m]"] = (
            -self.j_sei_law * param.M_sei / param.rho_sei
            if self.options["SEI"] != "none"
            else casadi.DM.zeros(n_n)
        )
        self._reaction_residuals = {
            "Intercalation flux [mol.m-2.s-1]": self.j - casadi.vertcat(*flux.values()),
            "SEI flux [mol.m-2.s-1]": self.j_sei - self.j_sei_law,
        }
        self.variables.update(
            {
                "Particle surface concentration [mol.m-3]": casadi.vertcat(
                    *self.c_s_surf.values()
                ),
                "Reaction overpotential [V]": casadi.vertcat(*eta_reaction.values()),
            }
        )
        for k in ELECTRODES:
            self.variables[f"{k.capitalize()} electrode open-circuit potential [V]"] = (
                self.U[k]
            )
            self.variables[f"{k.capitalize()} electrode entropic change [V.K-1]"] = (
                self.dUdT[k]
            )
        ocv = self.U["positive"][0] - self.U["negative"][-1]
        self.variables["Internal resistance [Ohm.m2]"] = casadi.fabs(
            (self.voltage - ocv) / self.i_cell
        )
        self.variables[
            "Negative electrode surface potential difference at separator interface [V]"
        ] = self.phi_s[n_p] - self.phi_e[self.slices["negative"].start]

    def _get_particle_diffusivity(self, electrode, T):
        param = self.electrode_param[electrode]
        c_s = self.c_s[self.particle_slices[electrode]]
        profiles = casadi.reshape(c_s, self.radial_pts[electrode], -1)
        sto = (casadi.sum1(profiles) / profiles.shape[0]).T / param.c_max
        D = param.D(sto, T)
        if casadi.jacobian(D, self.c_s).nnz() > 0:
            logger.warning(
                "The %s particle diffusivity depends on stoichiometry. It is evaluated "
                "at the mean concentration of each particle.",
                electrode,
            )
        return D

    def _set_particle(self):
        """Lithium transport in the particles."""
        dcdt, dqdt = [], []
        for k in ELECTRODES:
            R, D = self.electrode_param[k].R, self.D_s[k]
            nodes = self.electrode_slices[k]
            j, q = self.j[nodes], self.q[nodes]
            if self.options["particle"] == "Fickian diffusion":
                dcdt.append(self._get_fickian_rhs(k, j, D, R))
            else:
                dcdt.append(-3 / R * j)
            if self.options["particle"] == "quartic profile":
                dqdt.append(-30 * D / R**2 * q - 45 / (2 * R**2) * j)
            else:
                dqdt.append(casadi.DM.zeros(j.shape[0]))
        self.rhs["Particle concentration [mol.m-3]"] = casadi.vertcat(*dcdt)
        self.rhs["Average particle concentration flux [mol.m-4]"] = casadi.vertcat(
            *dqdt
        )

    def _get_fickian_rhs(self, electrode, j, D, R):
        """Spherical diffusion with one particle per column."""
        n_r = self.radial_pts[electrode]
        c_s = casadi.reshape(self.c_s[self.particle_slices[electrode]], n_r, -1)
        j, D = j.T, D.T
        if self.options["particle mesh"] == "uniform":
            gradient = casadi.mtimes(get_ninth_order_gradient_matrix(n_r), c_s)
            matrix, slope_weight = get_neumann_laplacian_matrix(n_r)
            curvature = casadi.mtimes(matrix, c_s)
            r = np.linspace(0, 1, n_r)
            slope = -j * R / D
            # Limit of the Laplacian at the centre, by l'Hopital's rule
            rows = [3 * curvature[0, :]]
            rows += [
                curvature[i, :] + 2 / r[i] * gradient[i, :] for i in range(1, n_r - 1)
            ]
            rows += [curvature[n_r - 1, :] + (slope_weight + 2) * slope]
            return casadi.vec(casadi.vertcat(*rows) * casadi.repmat(D / R**2, n_r, 1))

        matrix, nodes = get_chebyshev_gradient_matrix(n_r)
        gradient = casadi.mtimes(matrix, c_s)
        gradient = casadi.vertcat(
            casadi.DM.zeros(1, c_s.shape[1]),
            gradient[1 : n_r - 1, :],
            -j * R / (2 * D),
        )
        area = casadi.repmat(casadi.DM((nodes + 1) ** 2), 1, c_s.shape[1])
        divergence = casadi.mtimes(matrix, area * gradient)
        rows = [3 * casadi.mtimes(matrix, gradient)[0, :]]
        rows += [divergence[i, :] / (nodes[i] + 1) ** 2 for i in range(1, n_r)]
        return casadi.vec(casadi.vertcat(*rows) * casadi.repmat(4 * D / R**2, n_r, 1))

    def _set_electrode_potential(self):
        """Ohm's law in the solid, with the current applied at the collectors."""
        F, residuals = self.param.F, []
        for k in ELECTRODES:
            electrode, dx = self.electrode_param[k], self.dx[k]
            nodes = self.electrode_slices[k]
            phi_s = self.phi_s[nodes]
            source = dx * electrode.a * F * self.j_total[nodes]
            if k == "positive":
                source[0] -= self.i_cell
            else:
                source[-1] += self.i_cell
            residuals.append(
                integrated_divergence(phi_s[1:] - phi_s[:-1])
                - source * dx / electrode.sigma_eff
            )
        self._electrode_residual = casadi.vertcat(*residuals)

    def _get_effective_property(self, name):
        domains = zip(
            ("positive", "separator", "negative"),
            (self.param.p, self.param.s, self.param.n),
            strict=True,
        )
        return casadi.vertcat(
            *(
                getattr(domain, name)(self.c_e[nodes], self.T_cell[nodes])
                for domain, nodes in ((d, self.slices[k]) for k, d in domains)
            )
        )

    def _set_electrolyte(self):
        """Mass and charge conservation in the electrolyte."""
        param, widths = self.param, self.widths
        F, R = param.F, param.R
        n_s = self.var_pts["x_s"]
        porosity = np.concatenate(
            [
                np.full(self.var_pts[f"x_{k}"], domain.epsilon)
                for k, domain in (("p", param.p), ("s", param.s), ("n", param.n))
            ]
        )
        nodes_p, nodes_n = self.electrode_slices.values()

        def get_source(j):
            return casadi.vertcat(
                param.p.a * j[nodes_p], casadi.DM.zeros(n_s), param.n.a * j[nodes_n]
            )

        D_e = interpolate_to_edges(self._get_effective_property("D_e"), widths)
        self.kappa_e = self._get_effective_property("kappa_e")
        kappa_e = interpolate_to_edges(self.kappa_e, widths)
        grad_c_e = gradient_on_edges(self.c_e, widths)

        self.rhs["Electrolyte concentration [mol.m-3]"] = (
            integrated_divergence(D_e * grad_c_e) / widths
            + (1 - param.t_plus) * get_source(self.j_heat)
        ) / porosity

        i_diffusion = (
            2 * R * (1 - param.t_plus) / F * kappa_e * grad_c_e
            * interpolate_to_edges(self.T_cell, widths)
            / interpolate_to_edges(self.c_e, widths)
        )  # fmt: skip
        i_ohmic = -kappa_e * gradient_on_edges(self.phi_e, widths)
        residual = integrated_divergence(i_ohmic + i_diffusion) - F * widths * (
            get_source(self.j_total)
        )
        # The potential is grounded at the negative current collector
        if self.options["edge values"] == "extrapolated":
            ground = self.phi_e[-1] - self.phi_e[-2] / 3
        else:
            ground = self.phi_e[-1]
        self._electrolyte_residual = casadi.vertcat(residual[:-1], ground)

    def _get_nodal_gradient(self, values, interior_dx_n=None):
        """Second-order gradient at the nodes, including across the separator."""
        n_1 = self.slices["separator"].start
        n_2 = self.slices["negative"].start
        dx_p, dx_s, dx_n = self.dx.values()
        v = values
        return casadi.vertcat(
            (-3 * v[0] + 4 * v[1] - v[2]) / (2 * dx_p),
            (v[2:n_1] - v[: n_1 - 2]) / (2 * dx_p),
            2 * (v[n_1] - v[n_1 - 2]) / (3 * dx_p + dx_s),
            2 * (v[n_1 + 1] - v[n_1 - 1]) / (dx_p + 3 * dx_s),
            (v[n_1 + 2 : n_2] - v[n_1 : n_2 - 2]) / (2 * dx_s),
            2 * (v[n_2] - v[n_2 - 2]) / (dx_n + 3 * dx_s),
            2 * (v[n_2 + 1] - v[n_2 - 1]) / (3 * dx_n + dx_s),
            (v[n_2 + 2 :] - v[n_2:-2]) / (2 * (interior_dx_n or dx_n)),
            (3 * v[-1] - 4 * v[-2] + v[-3]) / (2 * dx_n),
        )

    @staticmethod
    def _get_electrode_gradient(phi_s, dx):
        return casadi.vertcat(
            (-3 * phi_s[0] + 4 * phi_s[1] - phi_s[2]) / (2 * dx),
            (phi_s[2:] - phi_s[:-2]) / (2 * dx),
            (3 * phi_s[-1] - 4 * phi_s[-2] + phi_s[-3]) / (2 * dx),
        )

    def _set_heat_sources(self):
        param = self.param
        F, R = param.F, param.R
        reversible, reaction, ohmic = {}, {}, {}
        for k in ELECTRODES:
            electrode, nodes = self.electrode_param[k], self.electrode_slices[k]
            current = F * electrode.a * self.j_heat[nodes]
            reversible[k] = current * self.T_electrode[k] * self.dUdT[k]
            reaction[k] = current * self.eta[k]
            grad_phi_s = self._get_electrode_gradient(self.phi_s[nodes], self.dx[k])
            ohmic[k] = electrode.sigma_eff * grad_phi_s**2

        def stack(source):
            zeros = casadi.DM.zeros(self.var_pts["x_s"])
            return casadi.vertcat(source["positive"], zeros, source["negative"])

        # MATLAB divides part of this gradient by the positive electrode spacing
        dx_n = self.dx["positive"] if self._has_quirks else None
        grad_c_e = self._get_nodal_gradient(self.c_e, dx_n)
        grad_phi_e = self._get_nodal_gradient(self.phi_e)
        chi = -2 * R * self.T_cell * (1 - param.t_plus) / F
        if self._has_quirks:
            # The diffusion term has the wrong sign and violates the energy balance
            chi = -chi
        self.Q_rev, self.Q_rxn = stack(reversible), stack(reaction)
        self.Q_ohm = stack(ohmic) + self.kappa_e * grad_phi_e * (
            grad_phi_e + chi * grad_c_e / self.c_e
        )
        self.variables.update(
            {
                "Reversible heating [W.m-3]": self.Q_rev,
                "Irreversible electrochemical heating [W.m-3]": self.Q_rxn,
                "Ohmic heating [W.m-3]": self.Q_ohm,
            }
        )

    def _set_thermal(self, surface_heat_fluxes):
        if self.options["thermal"] == "isothermal":
            dTdt = casadi.DM.zeros(self.T.shape[0])
        elif self.options["thermal"] == "x-full":
            dTdt = self._get_x_full_rhs(*surface_heat_fluxes)
        else:
            dTdt = self._get_lumped_rhs()
        self.rhs["Cell temperature [K]"] = dTdt

    def _get_x_full_rhs(self, flux_p, flux_n):
        param, pts = self.param, self.var_pts
        layers = (
            (pts["x_cp"], param.p.L_cc, param.p.lambda_cc, param.p.rho_c_p_cc),
            (pts["x_p"], param.p.L, param.p.lambda_, param.p.rho_c_p),
            (pts["x_s"], param.s.L, param.s.lambda_, param.s.rho_c_p),
            (pts["x_n"], param.n.L, param.n.lambda_, param.n.rho_c_p),
            (pts["x_cn"], param.n.L_cc, param.n.lambda_cc, param.n.rho_c_p_cc),
        )
        widths = np.concatenate([np.full(n, L / n) for n, L, _, _ in layers])
        conductivity = np.concatenate([np.full(n, k) for n, _, k, _ in layers])
        rho_c_p = np.concatenate([np.full(n, value) for n, _, _, value in layers])

        i_collector = self.i_cell
        if self._has_quirks and self.operating_mode == "power":
            # MATLAB divides the current by the voltage a second time
            i_collector = self.i_cell / self.voltage
        heating = casadi.vertcat(
            casadi.repmat(i_collector**2 / param.p.sigma_cc, pts["x_cp"], 1),
            self.Q_rev + self.Q_rxn + self.Q_ohm,
            casadi.repmat(i_collector**2 / param.n.sigma_cc, pts["x_cn"], 1),
        )
        if flux_p is None:
            flux_p = param.p.h_cc * (param.T_amb - self.T[0])
        if flux_n is None:
            flux_n = param.n.h_cc * (param.T_amb - self.T[-1])
        conduction = interpolate_to_edges(conductivity, widths) * gradient_on_edges(
            self.T, widths
        )
        divergence = integrated_divergence(conduction, -flux_p, flux_n)
        return (divergence / widths + heating) / rho_c_p

    def _get_lumped_rhs(self):
        param = self.param
        ocp = []
        for k in ELECTRODES:
            electrode, T = self.electrode_param[k], self.T_electrode[k]
            mean = casadi.sum1(self.c_s_surf[k]) / T.shape[0] / electrode.c_max
            ocp.append(electrode.U(mean * casadi.DM.ones(T.shape[0]), T))
        ocv = self._get_collector_difference(casadi.vertcat(*ocp))
        current = self.i_cell * param.A_cc
        heating = casadi.fabs(current) * casadi.fabs(ocv - self.voltage)
        if self.options["thermal"] == "lumped with entropic heat":
            dUdT = {k: casadi.sum1(v) / v.shape[0] for k, v in self.dUdT.items()}
            entropic = current * self.T * (dUdT["positive"] - dUdT["negative"])
            if self._has_quirks:
                # MATLAB flips the sign on discharge, unlike its x-full model
                entropic = casadi.if_else(self.i_cell > 0, entropic, -entropic)
            heating = heating + entropic
        cooling = param.h_total * param.A_cooling * (self.T - param.T_amb)
        return (heating - cooling) / param.heat_capacity

    def _set_control(self, control_residual):
        if control_residual is None:
            control = self.i_cell
        else:
            control = control_residual(self.i_cell, self.voltage)
        self.algebraic = {
            "Electrolyte potential [V]": self._electrolyte_residual,
            "Electrode potential [V]": self._electrode_residual,
            **self._reaction_residuals,
            "Current density [A.m-2]": control,
        }
        self.residual_scales = {
            "Electrolyte potential [V]": 1.0,
            "Electrode potential [V]": 1e-3,
            "Intercalation flux [mol.m-2.s-1]": 1e-5,
            "SEI flux [mol.m-2.s-1]": 1e-10,
            "Current density [A.m-2]": 1.0,
        }

    def _set_events(self):
        param = self.param
        # MATLAB always extrapolates the potential for these two checks
        voltage = self._get_collector_difference(self.phi_s, extrapolate=True)
        soc = self.variables["State of charge"]
        limits = {
            "Minimum voltage [V]": (voltage, param.voltage_low_cut, 1),
            "Maximum voltage [V]": (voltage, param.voltage_high_cut, -1),
            "Minimum state of charge": (soc, param.soc_low_cut, 1),
            "Maximum state of charge": (soc, param.soc_high_cut, -1),
            "Maximum temperature [K]": (casadi.mmax(self.T), param.T_max, -1),
            "Maximum negative particle surface stoichiometry": (
                casadi.mmax(self.c_s_surf["negative"]) / param.n.c_max,
                param.x_surf_max,
                -1,
            ),
        }
        self.events = {
            name: sign * (value - limit)
            for name, (value, limit, sign) in limits.items()
            if np.isfinite(limit)
        }
