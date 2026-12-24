from __future__ import annotations

from typing import Any

from pylionsimba.parameters import Torchio2016


def electrolyte_conductivity_isothermal_Torchio2016(c_e, T):
    """
    Conductivity [S.m-1] that LIONSIMBA uses when the thermal model is disabled.
    """
    return (
        4.1253e-2
        + 5.007e-4 * c_e
        - 4.7212e-7 * c_e**2
        + 1.5094e-10 * c_e**3
        - 1.6018e-14 * c_e**4
    )


def lico2_exchange_current_density_isothermal_Torchio2016(c_e, c_s_surf, c_s_max, T):
    """
    Exchange-current density [A.m-2] of LCO without temperature dependence.
    """
    return Torchio2016.lico2_exchange_current_density_Torchio2016(
        c_e, c_s_surf, c_s_max, Torchio2016.REFERENCE_TEMPERATURE
    )


def graphite_exchange_current_density_isothermal_Torchio2016(c_e, c_s_surf, c_s_max, T):
    """
    Exchange-current density [A.m-2] of graphite without temperature dependence.
    """
    return Torchio2016.graphite_exchange_current_density_Torchio2016(
        c_e, c_s_surf, c_s_max, Torchio2016.REFERENCE_TEMPERATURE
    )


def get_parameter_values() -> dict[str, Any]:
    """
    Torchio2016 parameters with the property laws of the isothermal MATLAB mode.

    LIONSIMBA switches to a constant electrolyte diffusivity and to a second
    conductivity polynomial when ``TemperatureEnabled = 0``. That conductivity is
    about five times lower than the temperature-dependent law at 298.15 K.
    """
    return {
        **Torchio2016.get_parameter_values(),
        "Electrolyte diffusivity [m2.s-1]": 7.5e-10,
        "Electrolyte conductivity [S.m-1]"
        "": electrolyte_conductivity_isothermal_Torchio2016,
        "Negative particle diffusivity [m2.s-1]": 3.9e-14,
        "Positive particle diffusivity [m2.s-1]": 1e-14,
        "Negative electrode exchange-current density [A.m-2]"
        "": graphite_exchange_current_density_isothermal_Torchio2016,
        "Positive electrode exchange-current density [A.m-2]"
        "": lico2_exchange_current_density_isothermal_Torchio2016,
    }
