from __future__ import annotations

import casadi
import numpy as np
import pybamm
import pytest
from scipy.io import loadmat

import pylionsimba
from pylionsimba.exceptions import ModelError

VOLTAGE = "Voltage [V]"
SOC = "State of charge"


@pytest.fixture(scope="module")
def simulation():
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.5)
    return pylionsimba.Simulation(pylionsimba.LIONSIMBA(parameter_values=values))


class TestSimulation:
    def test_rest_stays_at_rest(self, simulation):
        solution = simulation.solve(1000, current_density=0.0, dt=100)
        assert np.ptp(solution[VOLTAGE].entries) < 1e-9
        assert np.ptp(solution["Cell temperature [K]"].entries) < 1e-9

    @pytest.mark.parametrize("current_density", [-29.23, 20.0])
    def test_conservation(self, simulation, current_density):
        solution = simulation.solve(600, current_density=current_density, dt=60)
        param, widths = simulation.model.param, simulation.model.widths
        porosity = np.repeat(
            [param.p.epsilon, param.s.epsilon, param.n.epsilon], [10, 10, 10]
        )
        c_e = solution["Electrolyte concentration [mol.m-3]"].entries
        lithium = (widths * porosity) @ c_e
        np.testing.assert_allclose(lithium, lithium[0], rtol=1e-6)
        window = param.n.c_max * (param.x_100 - param.x_0)
        capacity = window * param.n.epsilon_s * param.n.L * param.F
        expected = 0.5 + current_density * solution.t / capacity
        np.testing.assert_allclose(solution[SOC].entries, expected, atol=1e-5)

    def test_tolerance_convergence(self, simulation):
        coarse = simulation.solve(300, current_density=-29.23, dt=30)
        tight = pylionsimba.Simulation(simulation.model, 1e-9, 1e-9)
        fine = tight.solve(300, current_density=-29.23, dt=30)
        difference = coarse[VOLTAGE].entries - fine[VOLTAGE].entries
        assert np.abs(difference).max() < 1e-5

    def test_power_control(self, simulation):
        solution = simulation.solve(60, power_density=80.0)
        power = solution["Current density [A.m-2]"].entries * solution[VOLTAGE].entries
        np.testing.assert_allclose(power, 80.0, rtol=1e-7)

    def test_voltage_control(self, simulation):
        solution = simulation.solve(120, voltage=3.95)
        np.testing.assert_allclose(solution[VOLTAGE].entries, 3.95, atol=1e-7)
        current = solution["Current density [A.m-2]"].entries
        assert current[0] > current[-1] > 0

    @pytest.mark.parametrize(
        "name, limit, current_density",
        [
            ("Lower voltage cut-off [V]", 3.7, -29.23),
            ("Upper voltage cut-off [V]", 4.1, 29.23),
        ],
    )
    def test_voltage_event(self, name, limit, current_density):
        values = pylionsimba.set_initial_soc(pybamm.ParameterValues("Torchio2016"), 0.5)
        values[name] = limit
        simulation = pylionsimba.Simulation(pylionsimba.LIONSIMBA({}, values))
        solution = simulation.solve(1e4, current_density=current_density, dt=10)
        kind = "Minimum" if current_density < 0 else "Maximum"
        assert solution.termination == f"{kind} voltage [V]"
        # The check uses the voltage extrapolated to the collectors
        assert solution[VOLTAGE].entries[-1] == pytest.approx(limit, abs=1e-3)

    def test_soc_event(self, simulation):
        solution = simulation.solve(1e4, current_density=-29.23, dt=10)
        assert solution.termination == "Minimum state of charge"
        limit = simulation.model.param.soc_low_cut
        assert solution[SOC].entries[-1] == pytest.approx(limit, abs=1e-5)

    def test_profile_equals_separate_solves(self, simulation):
        profile = pylionsimba.PiecewiseConstant([30, 45], [-20.0, 10.0])
        joined = simulation.solve(75, current_density=profile)
        first = simulation.solve(30, current_density=-20.0)
        second = simulation.solve(
            45, current_density=10.0, initial_state=first.last_state
        )
        separate = first + second
        np.testing.assert_allclose(separate.t, joined.t, atol=1e-9)
        np.testing.assert_allclose(
            separate[VOLTAGE].entries, joined[VOLTAGE].entries, atol=1e-6
        )

    def test_current_function(self, simulation):
        solution = simulation.solve(
            60, current_density=lambda t, V: -20 * casadi.sin(t / 20) ** 2
        )
        np.testing.assert_allclose(
            solution["Current density [A.m-2]"].entries,
            -20 * np.sin(solution.t / 20) ** 2,
            atol=1e-4,
        )

    def test_feedback_function(self, simulation):
        solution = simulation.solve(60, current_density=lambda t, V: 100 * (3.95 - V))
        np.testing.assert_allclose(
            solution["Current density [A.m-2]"].entries,
            100 * (3.95 - solution[VOLTAGE].entries),
            atol=1e-5,
        )

    def test_bad_arguments(self, simulation):
        with pytest.raises(ModelError, match="exactly one"):
            simulation.solve(10)
        with pytest.raises(ModelError, match="exactly one"):
            simulation.solve(10, current_density=1.0, voltage=4.0)
        with pytest.raises(ValueError, match="t_end"):
            simulation.solve(0, current_density=1.0)
        with pytest.raises(ValueError, match="same non-zero length"):
            pylionsimba.PiecewiseConstant([1, 2], [3])


class TestSolution:
    def test_access_and_export(self, simulation, tmp_path):
        solution = simulation.solve(10, current_density=-10.0)
        assert solution[VOLTAGE](0.5) == pytest.approx(
            solution[VOLTAGE].entries[:2].mean()
        )
        with pytest.raises(KeyError, match="not found"):
            solution["Volts"]
        filename = tmp_path / "result.mat"
        solution.save_mat(filename, [VOLTAGE, "Cell temperature [K]"])
        contents = loadmat(filename, squeeze_me=True)
        np.testing.assert_array_equal(contents["Voltage__V"], solution[VOLTAGE].entries)


class TestSeriesPack:
    def test_identical_isothermal_cells(self, simulation):
        options = {"thermal": "isothermal"}
        cells = [pylionsimba.LIONSIMBA(options) for _ in range(2)]
        pack = pylionsimba.Simulation(pylionsimba.SeriesPack(cells))
        single = pylionsimba.Simulation(pylionsimba.LIONSIMBA(options))
        pack_solution = pack.solve(100, current_density=-20.0, dt=10)
        solution = single.solve(100, current_density=-20.0, dt=10)
        np.testing.assert_allclose(
            pack_solution[VOLTAGE].entries, 2 * solution[VOLTAGE].entries, atol=1e-5
        )

    def test_heat_exchange_between_cells(self):
        cells = [pylionsimba.LIONSIMBA() for _ in range(3)]
        pack = pylionsimba.Simulation(pylionsimba.SeriesPack(cells))
        single = pylionsimba.Simulation(pylionsimba.LIONSIMBA())
        settings = {"current_density": -29.23, "dt": 30}
        solution = pack.solve(300, **settings)
        T = [
            solution[f"Cell {k} cell temperature [K]"].entries[:, -1] for k in (1, 2, 3)
        ]
        # Contact makes temperatures continuous, and only the outer faces are cooled
        assert T[0][-1] == pytest.approx(T[1][0], abs=1e-2)
        T_single = single.solve(300, **settings)["Cell temperature [K]"].entries[:, -1]
        assert T[1].mean() > T_single.mean()

    def test_shared_cell(self):
        cell = pylionsimba.LIONSIMBA({"thermal": "isothermal"})
        with pytest.raises(ModelError, match="separate"):
            pylionsimba.SeriesPack([cell, cell])
