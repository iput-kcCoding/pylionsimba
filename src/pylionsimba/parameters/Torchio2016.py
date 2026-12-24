from __future__ import annotations

from math import ceil
from typing import Any

import numpy as np

# Values of the constants used by LIONSIMBA
FARADAY = 96487.0
GAS_CONSTANT = 8.314
REFERENCE_TEMPERATURE = 298.15


def _arrhenius(activation_energy, T):
    return np.exp(
        -activation_energy / GAS_CONSTANT * (1 / T - 1 / REFERENCE_TEMPERATURE)
    )


def lico2_ocp_Torchio2016(sto):
    """
    LCO open-circuit potential as a function of stoichiometry [1].

    References
    ----------
    .. [1] M. Torchio et al. LIONSIMBA: A Matlab framework based on a finite volume
           model suitable for Li-ion battery design, simulation, and control. Journal
           of The Electrochemical Society, 163(7):A1192-A1205, 2016.

    Parameters
    ----------
    sto : symbol
        Electrode stoichiometry

    Returns
    -------
    symbol
        Open-circuit potential [V]
    """
    numerator = (
        -4.656
        + 88.669 * sto**2
        - 401.119 * sto**4
        + 342.909 * sto**6
        - 462.471 * sto**8
        + 433.434 * sto**10
    )
    denominator = (
        -1
        + 18.933 * sto**2
        - 79.532 * sto**4
        + 37.311 * sto**6
        - 73.083 * sto**8
        + 95.96 * sto**10
    )
    return numerator / denominator


def lico2_entropic_change_Torchio2016(sto):
    """
    LCO entropic change of the open-circuit potential [V.K-1] against stoichiometry.
    """
    numerator = (
        0.199521039
        - 0.928373822 * sto
        + 1.364550689000003 * sto**2
        - 0.6115448939999998 * sto**3
    )
    denominator = (
        1
        - 5.661479886999997 * sto
        + 11.47636191 * sto**2
        - 9.82431213599998 * sto**3
        + 3.048755063 * sto**4
    )
    return -0.001 * numerator / denominator


def graphite_ocp_Torchio2016(sto):
    """
    Graphite open-circuit potential [V] against stoichiometry.
    """
    return (
        0.7222
        + 0.1387 * sto
        + 0.029 * sto**0.5
        - 0.0172 / sto
        + 0.0019 / sto**1.5
        + 0.2808 * np.exp(0.9 - 15 * sto)
        - 0.7984 * np.exp(0.4465 * sto - 0.4108)
    )


def graphite_entropic_change_Torchio2016(sto):
    """
    Graphite entropic change of the open-circuit potential [V.K-1] against stoichiometry.
    """
    numerator = (
        0.005269056
        + 3.299265709 * sto
        - 91.79325798 * sto**2
        + 1004.911008 * sto**3
        - 5812.278127 * sto**4
        + 19329.7549 * sto**5
        - 37147.8947 * sto**6
        + 38379.18127 * sto**7
        - 16515.05308 * sto**8
    )
    denominator = (
        1
        - 48.09287227 * sto
        + 1017.234804 * sto**2
        - 10481.80419 * sto**3
        + 59431.3 * sto**4
        - 195881.6488 * sto**5
        + 374577.3152 * sto**6
        - 385821.1607 * sto**7
        + 165705.8597 * sto**8
    )
    return 0.001 * numerator / denominator


def lico2_diffusivity_Torchio2016(sto, T):
    """
    LCO particle diffusivity [m2.s-1] against stoichiometry and temperature [K].
    """
    return 1e-14 * _arrhenius(5000, T)


def graphite_diffusivity_Torchio2016(sto, T):
    """
    Graphite particle diffusivity [m2.s-1] against stoichiometry and temperature [K].
    """
    return 3.9e-14 * _arrhenius(5000, T)


def lico2_exchange_current_density_Torchio2016(c_e, c_s_surf, c_s_max, T):
    """
    Exchange-current density [A.m-2] of the reaction between LCO and LiPF6.

    Parameters
    ----------
    c_e : symbol
        Electrolyte concentration [mol.m-3]
    c_s_surf : symbol
        Particle surface concentration [mol.m-3]
    c_s_max : symbol
        Maximum particle concentration [mol.m-3]
    T : symbol
        Temperature [K]

    Returns
    -------
    symbol
        Exchange-current density [A.m-2]
    """
    k = 2.334e-11 * _arrhenius(5000, T)
    return FARADAY * k * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf) ** 0.5


def graphite_exchange_current_density_Torchio2016(c_e, c_s_surf, c_s_max, T):
    """
    Exchange-current density [A.m-2] of the reaction between graphite and LiPF6.

    Parameters
    ----------
    c_e : symbol
        Electrolyte concentration [mol.m-3]
    c_s_surf : symbol
        Particle surface concentration [mol.m-3]
    c_s_max : symbol
        Maximum particle concentration [mol.m-3]
    T : symbol
        Temperature [K]

    Returns
    -------
    symbol
        Exchange-current density [A.m-2]
    """
    k = 5.031e-11 * _arrhenius(5000, T)
    return FARADAY * k * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf) ** 0.5


def electrolyte_diffusivity_Torchio2016(c_e, T):
    """
    Diffusivity [m2.s-1] of LiPF6 against concentration [mol.m-3] and temperature [K].
    """
    exponent = -4.43 - 54 / (T - 229 - 5e-3 * c_e) - 0.22e-3 * c_e
    return 1e-4 * 10**exponent


def electrolyte_conductivity_Torchio2016(c_e, T):
    """
    Conductivity [S.m-1] of LiPF6 against concentration [mol.m-3] and temperature [K].
    """
    polynomial = (
        (-10.5 + 0.668e-3 * c_e + 0.494e-6 * c_e**2)
        + (0.074 - 1.78e-5 * c_e - 8.86e-10 * c_e**2) * T
        + (-6.96e-5 + 2.8e-8 * c_e) * T**2
    )
    return 1e-4 * c_e * polynomial**2


def _get_lumped_thermal_values(electrode_area: float) -> dict[str, float]:
    """Mass and mean heat capacity of the 49-layer pouch cell."""
    layers = 49
    layer_area = electrode_area / layers
    pouch_volume = 2 * 332.74e-3 * 99.06e-3 * 160e-6
    electrolyte_length = 80e-6 * 0.385 + 25e-6 * 0.724 + 88e-6 * 0.485
    masses_and_heat_capacities = [
        (2700 * layer_area * ceil(layers / 2) * 10e-6, 897),
        (2500 * electrode_area * 80e-6 * (1 - 0.385 - 0.025), 700),
        (1100 * electrode_area * 25e-6 * (1 - 0.724), 700),
        (2500 * electrode_area * 88e-6 * (1 - 0.485 - 0.0326), 700),
        (8940 * layer_area * ceil((layers + 1) / 2) * 10e-6, 385),
        (1290 * electrode_area * electrolyte_length, 134.1),
        (1150 * pouch_volume, 1464.8),
    ]
    mass = sum(m for m, _ in masses_and_heat_capacities)
    heat_capacity = sum(m * c for m, c in masses_and_heat_capacities) / mass
    return {
        "Cell mass [kg]": mass,
        "Cell specific heat capacity [J.kg-1.K-1]": heat_capacity,
    }


def get_parameter_values() -> dict[str, Any]:
    """
    Parameters of the 60 A.h LCO/graphite pouch cell that LIONSIMBA uses by default.

    The values are those of ``Parameters_init.m`` in LIONSIMBA 2.1 [1]. Names that
    PyBaMM does not define are only read by :class:`pylionsimba.LIONSIMBA`.

    .. note::
        LIONSIMBA models one electrode pair. The 49-layer geometry only enters the
        lumped thermal model and the conversion between amps and current density.

    References
    ----------
    .. [1] M. Torchio et al. LIONSIMBA: A Matlab framework based on a finite volume
           model suitable for Li-ion battery design, simulation, and control. Journal
           of The Electrochemical Society, 163(7):A1192-A1205, 2016.
    """
    capacity = 60.0
    electrode_area = capacity / 29.23
    layers = 49
    height = 332.74e-3
    c_n_max = 30555.0
    c_p_max = 51554.0
    # Stoichiometry limits of the state-of-charge window
    x_0, x_100, y_100, y_0 = 0.01429, 0.85510, 0.49550, 0.99174
    initial_soc = 0.8551
    # LIONSIMBA scales the solid conductivity with the active material fraction
    active_n, active_p = 1 - 0.485 - 0.0326, 1 - 0.385 - 0.025
    return {
        "chemistry": "lithium_ion",
        # constants
        "Faraday constant [C.mol-1]": FARADAY,
        "Ideal gas constant [J.K-1.mol-1]": GAS_CONSTANT,
        # sei
        "SEI open-circuit potential [V]": 0.4,
        "SEI reaction exchange current density [A.m-2]": 0.80e-10,
        "SEI ionic conductivity [S.m-1]": 3.79e-7,
        "SEI molar mass [kg.mol-1]": 73e-3,
        "SEI density [kg.m-3]": 2500.0,
        "Initial SEI resistance [Ohm.m2]": 0.01,
        "SEI reference current density [A.m-2]": 29.23,
        "SEI current density exponent": 2.0,
        # cell
        "Negative current collector thickness [m]": 10e-6,
        "Negative electrode thickness [m]": 88e-6,
        "Separator thickness [m]": 25e-6,
        "Positive electrode thickness [m]": 80e-6,
        "Positive current collector thickness [m]": 10e-6,
        "Electrode height [m]": height,
        "Electrode width [m]": electrode_area / layers / height,
        "Negative tab width [m]": 40e-3,
        "Negative tab centre y-coordinate [m]": 0.03,
        "Negative tab centre z-coordinate [m]": height,
        "Positive tab width [m]": 40e-3,
        "Positive tab centre y-coordinate [m]": 0.095,
        "Positive tab centre z-coordinate [m]": height,
        "Cell cooling surface area [m2]": 2 * 40e-3 * 0.75 * 99.06e-3,
        "Cell volume [m3]": electrode_area * 193e-6,
        **_get_lumped_thermal_values(electrode_area),
        "Negative current collector conductivity [S.m-1]": 5.96e7,
        "Positive current collector conductivity [S.m-1]": 3.55e7,
        "Negative current collector density [kg.m-3]": 8940.0,
        "Positive current collector density [kg.m-3]": 2700.0,
        "Negative current collector specific heat capacity [J.kg-1.K-1]": 385.0,
        "Positive current collector specific heat capacity [J.kg-1.K-1]": 897.0,
        "Negative current collector thermal conductivity [W.m-1.K-1]": 401.0,
        "Positive current collector thermal conductivity [W.m-1.K-1]": 237.0,
        "Nominal cell capacity [A.h]": capacity,
        "Current function [A]": capacity,
        "Contact resistance [Ohm]": 0,
        # negative electrode
        "Negative electrode conductivity [S.m-1]": 100.0 * active_n / (1 - 0.485),
        "Maximum concentration in negative electrode [mol.m-3]": c_n_max,
        "Negative particle diffusivity [m2.s-1]": graphite_diffusivity_Torchio2016,
        "Negative electrode OCP [V]": graphite_ocp_Torchio2016,
        "Negative electrode porosity": 0.485,
        "Negative electrode active material volume fraction": active_n,
        "Negative particle radius [m]": 2e-6,
        "Negative electrode Bruggeman coefficient (electrolyte)": 4.0,
        "Negative electrode Bruggeman coefficient (electrode)": 1.0,
        "Negative electrode exchange-current density [A.m-2]"
        "": graphite_exchange_current_density_Torchio2016,
        "Negative electrode charge transfer coefficient": 0.5,
        "Negative electrode double-layer capacity [F.m-2]": 0.2,
        "Negative electrode density [kg.m-3]": 2500.0,
        "Negative electrode specific heat capacity [J.kg-1.K-1]": 700.0,
        "Negative electrode thermal conductivity [W.m-1.K-1]": 1.7,
        "Negative electrode OCP entropic change [V.K-1]"
        "": graphite_entropic_change_Torchio2016,
        # positive electrode
        "Positive electrode conductivity [S.m-1]": 100.0 * active_p / (1 - 0.385),
        "Maximum concentration in positive electrode [mol.m-3]": c_p_max,
        "Positive particle diffusivity [m2.s-1]": lico2_diffusivity_Torchio2016,
        "Positive electrode OCP [V]": lico2_ocp_Torchio2016,
        "Positive electrode porosity": 0.385,
        "Positive electrode active material volume fraction": active_p,
        "Positive particle radius [m]": 2e-6,
        "Positive electrode Bruggeman coefficient (electrolyte)": 4.0,
        "Positive electrode Bruggeman coefficient (electrode)": 1.0,
        "Positive electrode exchange-current density [A.m-2]"
        "": lico2_exchange_current_density_Torchio2016,
        "Positive electrode charge transfer coefficient": 0.5,
        "Positive electrode double-layer capacity [F.m-2]": 0.2,
        "Positive electrode density [kg.m-3]": 2500.0,
        "Positive electrode specific heat capacity [J.kg-1.K-1]": 700.0,
        "Positive electrode thermal conductivity [W.m-1.K-1]": 2.1,
        "Positive electrode OCP entropic change [V.K-1]"
        "": lico2_entropic_change_Torchio2016,
        # separator
        "Separator porosity": 0.724,
        "Separator Bruggeman coefficient (electrolyte)": 4.0,
        "Separator density [kg.m-3]": 1100.0,
        "Separator specific heat capacity [J.kg-1.K-1]": 700.0,
        "Separator thermal conductivity [W.m-1.K-1]": 0.16,
        # electrolyte
        "Initial concentration in electrolyte [mol.m-3]": 1000.0,
        "Cation transference number": 0.364,
        "Thermodynamic factor": 1.0,
        "Electrolyte diffusivity [m2.s-1]": electrolyte_diffusivity_Torchio2016,
        "Electrolyte conductivity [S.m-1]": electrolyte_conductivity_Torchio2016,
        # experiment
        "Reference temperature [K]": REFERENCE_TEMPERATURE,
        "Ambient temperature [K]": 298.15,
        "Initial temperature [K]": 298.15,
        "Maximum temperature [K]": 0.99 * 328.15,
        "Negative current collector surface heat transfer coefficient [W.m-2.K-1]": 1.0,
        "Positive current collector surface heat transfer coefficient [W.m-2.K-1]": 1.0,
        "Negative tab heat transfer coefficient [W.m-2.K-1]": 0.0,
        "Positive tab heat transfer coefficient [W.m-2.K-1]": 0.0,
        "Edge heat transfer coefficient [W.m-2.K-1]": 0.0,
        "Total heat transfer coefficient [W.m-2.K-1]": 150.0,
        "Number of electrodes connected in parallel to make a cell": float(layers),
        "Number of cells connected in series to make a battery": 1.0,
        "Lower voltage cut-off [V]": 2.5,
        "Upper voltage cut-off [V]": 4.3,
        "Open-circuit voltage at 0% SOC [V]": 2.5,
        "Open-circuit voltage at 100% SOC [V]": 4.3,
        "Lower state of charge cut-off": 0.009,
        "Upper state of charge cut-off": 0.90,
        "Negative electrode stoichiometry at 0% SOC": x_0,
        "Negative electrode stoichiometry at 100% SOC": x_100,
        "Positive electrode stoichiometry at 0% SOC": y_0,
        "Positive electrode stoichiometry at 100% SOC": y_100,
        "Initial concentration in negative electrode [mol.m-3]": (
            initial_soc * (x_100 - x_0) + x_0
        )
        * c_n_max,
        "Initial concentration in positive electrode [mol.m-3]": (
            initial_soc * (y_100 - y_0) + y_0
        )
        * c_p_max,
    }
