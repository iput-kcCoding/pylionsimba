from __future__ import annotations

from typing import Any

import casadi
import numpy as np
import pybamm

from pylionsimba.exceptions import ParameterError
from pylionsimba.logger import logger


class DomainParameters:
    """
    Scalar parameters of an electrode, the separator or a current collector.

    Parameters
    ----------
    main_param : :class:`CellParameters`
        Parameters of the whole cell.
    domain : str
        ``"negative"``, ``"positive"`` or ``"separator"``.
    """

    def __init__(self, main_param: CellParameters, domain: str) -> None:
        self.domain = domain
        self.main_param = main_param
        get = main_param.get_scalar
        Domain = domain.capitalize()
        layer = Domain if domain == "separator" else f"{Domain} electrode"
        self.L = get(f"{layer} thickness [m]")
        self.epsilon = get(f"{layer} porosity")
        b_e = get(f"{layer} Bruggeman coefficient (electrolyte)")
        self.transport_efficiency = self.epsilon**b_e
        # Thermal values are optional and stay undefined if they are missing
        self.rho_c_p = get(f"{layer} density [kg.m-3]", np.nan) * get(
            f"{layer} specific heat capacity [J.kg-1.K-1]", np.nan
        )
        self.lambda_ = get(f"{layer} thermal conductivity [W.m-1.K-1]", np.nan)
        if domain != "separator":
            self._set_electrode_parameters(Domain, get)

    def _set_electrode_parameters(self, Domain, get):
        self.R = get(f"{Domain} particle radius [m]")
        self.epsilon_s = get(f"{Domain} electrode active material volume fraction")
        self.a = 3 * self.epsilon_s / self.R
        b_s = get(f"{Domain} electrode Bruggeman coefficient (electrode)")
        sigma = get(f"{Domain} electrode conductivity [S.m-1]")
        self.sigma_eff = sigma * (1 - self.epsilon) ** b_s
        self.c_max = get(f"Maximum concentration in {self.domain} electrode [mol.m-3]")
        self.c_init = get(f"Initial concentration in {self.domain} electrode [mol.m-3]")
        if not 0 < self.c_init < self.c_max:
            raise ParameterError(
                f"the initial concentration in the {self.domain} electrode must lie "
                "between zero and the maximum concentration"
            )
        collector = f"{Domain} current collector"
        self.L_cc = get(f"{collector} thickness [m]", np.nan)
        self.sigma_cc = get(f"{collector} conductivity [S.m-1]", np.nan)
        self.rho_c_p_cc = get(f"{collector} density [kg.m-3]", np.nan) * get(
            f"{collector} specific heat capacity [J.kg-1.K-1]", np.nan
        )
        self.lambda_cc = get(f"{collector} thermal conductivity [W.m-1.K-1]", np.nan)
        self.h_cc = get(f"{collector} surface heat transfer coefficient [W.m-2.K-1]", 0)

    def D(self, sto, T):
        """Particle diffusivity [m2.s-1]."""
        name = f"{self.domain.capitalize()} particle diffusivity [m2.s-1]"
        return self.main_param.evaluate(name, sto, T)

    def U(self, sto, T):
        """Open-circuit potential [V]."""
        name = f"{self.domain.capitalize()} electrode OCP [V]"
        reference = self.main_param.evaluate(name, sto)
        return reference + (T - self.main_param.T_ref) * self.dUdT(sto)

    def dUdT(self, sto):
        """Entropic change of the open-circuit potential [V.K-1]."""
        name = f"{self.domain.capitalize()} electrode OCP entropic change [V.K-1]"
        return self.main_param.evaluate(name, sto)

    def j0(self, c_e, c_s_surf, T):
        """Exchange-current density [A.m-2]."""
        name = f"{self.domain.capitalize()} electrode exchange-current density [A.m-2]"
        c_max = self.c_max * casadi.DM.ones(c_s_surf.shape)
        return self.main_param.evaluate(name, c_e, c_s_surf, c_max, T)

    def D_e(self, c_e, T):
        """Effective electrolyte diffusivity [m2.s-1]."""
        diffusivity = self.main_param.evaluate(
            "Electrolyte diffusivity [m2.s-1]", c_e, T
        )
        return self.transport_efficiency * diffusivity

    def kappa_e(self, c_e, T):
        """Effective electrolyte conductivity [S.m-1]."""
        conductivity = self.main_param.evaluate(
            "Electrolyte conductivity [S.m-1]", c_e, T
        )
        return self.transport_efficiency * conductivity


class CellParameters:
    """
    Numerical view of a PyBaMM parameter set, with CasADi-valued functions.

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`, str or dict
        Any PyBaMM lithium-ion parameter set for a single-phase cell.
    """

    def __init__(self, parameter_values: pybamm.ParameterValues | str | dict) -> None:
        if not isinstance(parameter_values, pybamm.ParameterValues):
            parameter_values = pybamm.ParameterValues(parameter_values)
        self.parameter_values = parameter_values
        self._functions: dict[tuple[str, int, int], casadi.Function] = {}
        get = self.get_scalar

        self.F = get("Faraday constant [C.mol-1]", pybamm.constants.F.value)
        self.R = get("Ideal gas constant [J.K-1.mol-1]", pybamm.constants.R.value)
        self.T_ref = get("Reference temperature [K]")
        self.T_amb = get("Ambient temperature [K]", self.T_ref)
        self.T_init = get("Initial temperature [K]", self.T_ref)
        self.c_e_init = get("Initial concentration in electrolyte [mol.m-3]")
        self.t_plus = get("Cation transference number")
        if get("Thermodynamic factor", 1.0) != 1:
            raise ParameterError("LIONSIMBA assumes a thermodynamic factor of one")

        self.n = DomainParameters(self, "negative")
        self.s = DomainParameters(self, "separator")
        self.p = DomainParameters(self, "positive")

        self.A_cc = (
            get("Electrode height [m]")
            * get("Electrode width [m]")
            * get("Number of electrodes connected in parallel to make a cell", 1)
        )
        self.A_cooling = get("Cell cooling surface area [m2]", 2 * self.A_cc)
        self.h_total = get("Total heat transfer coefficient [W.m-2.K-1]", 0)
        self.heat_capacity = self._get_heat_capacity()
        self.voltage_low_cut = get("Lower voltage cut-off [V]")
        self.voltage_high_cut = get("Upper voltage cut-off [V]")
        self.soc_low_cut = get("Lower state of charge cut-off", -np.inf)
        self.soc_high_cut = get("Upper state of charge cut-off", np.inf)
        self.T_max = get("Maximum temperature [K]", np.inf)
        self.x_surf_max = get("Maximum negative particle surface stoichiometry", np.inf)
        self._set_stoichiometry_window()
        self._set_sei_parameters()

    def get_scalar(self, name: str, default: float | None = None) -> float:
        """
        Look up a number.

        Parameters
        ----------
        name : str
            Parameter name including its unit.
        default : float, optional
            Value returned for a missing parameter. Without it, an error is raised.
        """
        try:
            value = self.parameter_values[name]
        except KeyError as error:
            if default is None:
                raise ParameterError(f"parameter '{name}' is missing") from error
            return float(default)
        if callable(value):
            T_ref = self.get_scalar("Reference temperature [K]")
            value = casadi.DM(self.evaluate(name, casadi.DM(T_ref)))
        try:
            return float(value)
        except TypeError as error:
            raise ParameterError(f"parameter '{name}' must be a constant") from error

    def evaluate(self, name: str, *arguments: casadi.SX) -> casadi.SX:
        """
        Evaluate a functional or constant parameter on CasADi column vectors.

        Parameters
        ----------
        name : str
            Parameter name including its unit.
        *arguments : casadi.SX or casadi.DM
            Function inputs of equal length, in the order PyBaMM passes them.
        """
        arguments = [casadi.SX(argument) for argument in arguments]
        size = max(argument.shape[0] for argument in arguments)
        arguments = [
            casadi.repmat(argument, size, 1) if argument.shape[0] == 1 else argument
            for argument in arguments
        ]
        key = (name, len(arguments), size)
        if key not in self._functions:
            self._functions[key] = self._convert(name, len(arguments), size)
        return self._functions[key](*arguments)

    def _convert(self, name, n_arguments, size):
        """Translate the PyBaMM expression of a parameter to a CasADi function."""
        inputs = {
            f"input {i}": pybamm.StateVector(slice(i * size, (i + 1) * size))
            for i in range(n_arguments)
        }
        try:
            symbol = self.parameter_values.process_symbol(
                pybamm.FunctionParameter(name, inputs)
            )
        except KeyError as error:
            raise ParameterError(f"parameter '{name}' is missing") from error
        variables = [casadi.MX.sym(f"input_{i}", size) for i in range(n_arguments)]
        value = casadi.MX(symbol.to_casadi(y=casadi.vertcat(*variables)))
        if value.shape[0] != size:
            value = casadi.repmat(value, size, 1)
        function = casadi.Function("parameter", variables, [value])
        try:
            return function.expand()
        except RuntimeError as error:
            raise ParameterError(
                f"parameter '{name}' cannot be expressed with elementary operations "
                "(interpolated data is not supported)"
            ) from error

    def _get_heat_capacity(self):
        """Heat capacity of the cell [J.K-1]."""
        try:
            return self.get_scalar("Cell mass [kg]") * self.get_scalar(
                "Cell specific heat capacity [J.kg-1.K-1]"
            )
        except ParameterError:
            layers = [
                (self.n.L_cc, self.n.rho_c_p_cc),
                (self.n.L, self.n.rho_c_p),
                (self.s.L, self.s.rho_c_p),
                (self.p.L, self.p.rho_c_p),
                (self.p.L_cc, self.p.rho_c_p_cc),
            ]
            return self.A_cc * sum(L * rho_c_p for L, rho_c_p in layers)

    def _set_stoichiometry_window(self):
        names = [
            f"{electrode} electrode stoichiometry at {soc}% SOC"
            for electrode, soc in (
                ("Negative", 0),
                ("Negative", 100),
                ("Positive", 100),
                ("Positive", 0),
            )
        ]
        try:
            window = [self.get_scalar(name) for name in names]
        except ParameterError:
            logger.info("Computing the stoichiometry window from the voltage limits")
            window = pybamm.lithium_ion.get_min_max_stoichiometries(
                self.parameter_values
            )
        self.x_0, self.x_100, self.y_100, self.y_0 = (float(value) for value in window)

    def _set_sei_parameters(self):
        get = self.get_scalar
        self.U_sei = get("SEI open-circuit potential [V]", np.nan)
        self.j0_sei = get("SEI reaction exchange current density [A.m-2]", np.nan)
        self.kappa_sei = get("SEI ionic conductivity [S.m-1]", np.nan)
        self.M_sei = get("SEI molar mass [kg.mol-1]", np.nan)
        self.rho_sei = get("SEI density [kg.m-3]", np.nan)
        self.R_sei_init = get("Initial SEI resistance [Ohm.m2]", np.nan)
        self.i_sei_ref = get("SEI reference current density [A.m-2]", np.nan)
        self.sei_exponent = get("SEI current density exponent", np.nan)

    def check_thermal_parameters(self, x_full: bool) -> None:
        """
        Raise an error if values for a thermal model are missing.

        Parameters
        ----------
        x_full : bool
            Whether to check the layer properties in addition to the heat capacity.
        """
        values = [self.heat_capacity]
        if x_full:
            for electrode in (self.n, self.p):
                values += [electrode.L_cc, electrode.sigma_cc, electrode.lambda_cc]
                values += [electrode.rho_c_p_cc]
            values += [d.rho_c_p * d.lambda_ for d in (self.n, self.s, self.p)]
        if np.isnan(values).any():
            raise ParameterError(
                "the parameter set has no complete thermal data, use the option "
                "{'thermal': 'isothermal'}"
            )

    def get_stoichiometries(self, soc: float) -> tuple[float, float]:
        """
        Negative and positive electrode stoichiometry at a state of charge.

        Parameters
        ----------
        soc : float
            State of charge between 0 and 1.
        """
        x = self.x_0 + soc * (self.x_100 - self.x_0)
        y = self.y_0 + soc * (self.y_100 - self.y_0)
        return x, y


def set_initial_soc(
    parameter_values: pybamm.ParameterValues, soc: float
) -> pybamm.ParameterValues:
    """
    Copy a parameter set and set the initial concentrations for a state of charge.

    Parameters
    ----------
    parameter_values : :class:`pybamm.ParameterValues`
        Parameter set to copy.
    soc : float
        State of charge between 0 and 1.
    """
    if not 0 <= soc <= 1:
        raise ParameterError("the state of charge must lie between 0 and 1")
    param = CellParameters(parameter_values)
    x, y = param.get_stoichiometries(soc)
    updated = parameter_values.copy()
    values: dict[str, Any] = {
        "Initial concentration in negative electrode [mol.m-3]": x * param.n.c_max,
        "Initial concentration in positive electrode [mol.m-3]": y * param.p.c_max,
    }
    updated.update(values)
    return updated
