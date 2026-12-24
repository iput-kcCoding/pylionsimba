from __future__ import annotations

import numpy as np
import pybamm
import pytest

import pylionsimba
from pylionsimba.exceptions import OptionError, ParameterError


class TestCellParameters:
    def test_entry_points(self):
        for name in ("Torchio2016", "Torchio2016_isothermal"):
            assert name in list(pybamm.parameter_sets)

    def test_one_c_current(self):
        # The MATLAB examples state 29.23 A/m2 for 1C
        param = pylionsimba.CellParameters("Torchio2016")
        window = param.n.c_max * (param.x_100 - param.x_0)
        capacity = window * param.n.epsilon_s * param.n.L * param.F
        assert capacity / 3600 == pytest.approx(29.23, rel=0.02)

    @pytest.mark.parametrize("soc", [0.0, 0.35, 1.0])
    def test_set_initial_soc(self, soc):
        values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), soc)
        model = pylionsimba.LIONSIMBA({"thermal": "isothermal"}, values)
        solution = pylionsimba.Simulation(model).solve(
            1, current_density=0.0, check_events=False
        )
        assert solution["State of charge"].entries[0] == pytest.approx(soc, abs=1e-9)

    def test_set_initial_soc_does_not_change_input(self):
        values = pybamm.ParameterValues("Torchio2016")
        name = "Initial concentration in negative electrode [mol.m-3]"
        before = values[name]
        pylionsimba.set_initial_soc(values, 0.1)
        assert values[name] == before

    def test_missing_parameter(self):
        values = pybamm.ParameterValues("Torchio2016")
        del values["Separator thickness [m]"]
        with pytest.raises(ParameterError, match="Separator thickness"):
            pylionsimba.CellParameters(values)

    def test_missing_thermal_parameters(self):
        with pytest.raises(ParameterError, match="thermal"):
            pylionsimba.LIONSIMBA(parameter_values="Prada2013")
        pylionsimba.LIONSIMBA({"thermal": "isothermal"}, "Prada2013")

    @pytest.mark.parametrize("name", ["Chen2020", "Marquis2019"])
    def test_pybamm_parameter_sets(self, name):
        model = pylionsimba.LIONSIMBA({"thermal": "isothermal"}, name)
        solution = pylionsimba.Simulation(model).solve(60, current_density=-5.0)
        assert np.all(np.diff(solution["Voltage [V]"].entries) < 0)


class TestOptions:
    @pytest.mark.parametrize(
        "options", [{"thermal": "warm"}, {"thermals": "lumped"}, {"SEI": "true"}]
    )
    def test_bad_options(self, options):
        with pytest.raises(OptionError):
            pylionsimba.LIONSIMBA(options)

    def test_bad_mesh(self):
        with pytest.raises(OptionError, match="unknown mesh"):
            pylionsimba.LIONSIMBA(var_pts={"x": 10})
        with pytest.raises(OptionError, match="at least 3"):
            pylionsimba.LIONSIMBA(var_pts={"x_p": 2})
        with pytest.raises(OptionError, match="radial"):
            pylionsimba.LIONSIMBA({"particle": "Fickian diffusion"}, var_pts={"r_p": 5})
