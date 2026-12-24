from pathlib import Path

import casadi
import numpy as np
import pybamm
import pytest
from scipy.io import loadmat

import pylionsimba

# Residuals of the unmodified batteryModel.m, see validation/octave
DATA = loadmat(
    Path(__file__).parents[1] / "data" / "octave_residuals.mat",
    squeeze_me=True,
    struct_as_record=False,
)
VAR_PTS = {"x_p": 7, "x_s": 5, "x_n": 6, "x_cp": 4, "x_cn": 3, "r_p": 11, "r_n": 12}
FICKIAN = {"particle": "Fickian diffusion"}
OPTIONS = {
    "pde_parabolic": {},
    "pde_conduction": {},
    "isothermal_parabolic": {"thermal": "isothermal"},
    "lumped": {"thermal": "lumped"},
    "lumped_entropic_discharge": {"thermal": "lumped with entropic heat"},
    "lumped_entropic_charge": {"thermal": "lumped with entropic heat"},
    "polynomial": {"particle": "quartic profile"},
    "fick_fdm9": FICKIAN,
    "fick_chebyshev": {**FICKIAN, "particle mesh": "Chebyshev"},
    "edge_interpolated": {"edge values": "extrapolated"},
    "ageing_charge": {"SEI": "tafel"},
    "ageing_discharge": {"SEI": "tafel"},
    "power": {},
    "voltage": {},
    "pack3": {},
}
MODES = {1: "current", 2: "power", 3: "voltage"}


def get_model(name, quirks="true"):
    options = {**OPTIONS[name], "MATLAB quirks": quirks}
    isothermal = options.get("thermal") == "isothermal"
    parameter_set = "Torchio2016_isothermal" if isothermal else "Torchio2016"
    base = pylionsimba.set_initial_soc(pybamm.ParameterValues(parameter_set), 0.6)
    changes = [{}]
    if name == "pack3":
        changes = [
            {},
            {"Positive electrode thickness [m]": 160e-6},
            {"Positive current collector thermal conductivity [W.m-1.K-1]": 150.0},
        ]
    cells = []
    for change in changes:
        parameter_values = base.copy()
        parameter_values.update(change)
        cells.append(pylionsimba.LIONSIMBA(options, parameter_values, VAR_PTS))
    return pylionsimba.SeriesPack(cells) if len(cells) > 1 else cells[0]


def get_control(mode, value):
    return {
        "current": lambda i, voltage: i - value,
        "power": lambda i, voltage: i - value / voltage,
        "voltage": lambda i, voltage: voltage - value,
    }[mode]


def get_relative_errors(name, quirks="true"):
    """Largest error of every equation block, relative to the block's magnitude."""
    reference = DATA[name]
    model = get_model(name, quirks)
    mode = MODES[int(reference.mode)]
    model.build(mode, get_control(mode, float(reference.input)))
    cells = model.cells if name == "pack3" else [model]
    # MATLAB evaluates with dx/dt = 0, so the residual is minus the rhs
    symbols, equations = [], []
    for cell in cells:
        symbols += [cell.x, cell.z]
        equations += [-casadi.densify(value) for value in cell.rhs_in_order()]
        equations += list(cell.algebraic.values())
    function = casadi.Function("f", [casadi.vertcat(*symbols)], [*equations])
    values = [np.asarray(value).ravel() for value in function(reference.Y)]
    errors, start = {}, 0
    keys = [
        (number, key)
        for number, cell in enumerate(cells)
        for key in [*cell.states, *(f"{key} residual" for key in cell.algebraic)]
    ]
    for (number, key), value in zip(keys, values, strict=True):
        cell, param = cells[number], cells[number].param
        expected = reference.res[start : start + value.size].copy()
        state = np.asarray(reference.Y[start : start + value.size])
        start += value.size
        if name == "fick_fdm9" and key == "Particle concentration [mol.m-3]":
            # MATLAB multiplies these rows by the squared particle radius
            expected /= param.p.R**2
        if name == "power" and key == "Electrode potential [V] residual":
            value = combine_power_rows(cell, reference, value)
        scale = np.abs(expected).max()
        # Round-off of A*T in MATLAB is about 1e-6 K/s
        floor = 5e-6 if key == "Cell temperature [K]" else 1e-22
        error = np.abs(value - expected).max()
        errors[number, key] = error / (scale + floor / 1e-9)
        assert state.size == value.size
    return errors


def combine_power_rows(cell, reference, value):
    """Rebuild the power balance that MATLAB uses as its last electrode row."""
    nodes = cell.phi_s.shape[0]
    offset = cell.x.shape[0] + nodes
    phi_s = reference.Y[offset : offset + nodes]
    i_cell, voltage = reference.Y[-1], phi_s[0] - phi_s[-1]
    g_p = cell.param.p.sigma_eff / cell.dx["positive"]
    g_n = cell.param.n.sigma_eff / cell.dx["negative"]
    value = value.copy()
    value[-1] = (
        phi_s[0] * g_p * value[0]
        + phi_s[-1] * g_n * value[-1]
        - voltage * i_cell
        + reference.input
    )
    return value


class TestMatlabResiduals:
    @pytest.mark.parametrize("name", OPTIONS)
    def test_equations_match_matlab(self, name):
        for key, error in get_relative_errors(name).items():
            assert error < 1e-9, key

    @pytest.mark.parametrize(
        "name", ["pde_parabolic", "power", "lumped_entropic_discharge"]
    )
    def test_corrections_change_only_the_temperature(self, name):
        errors = get_relative_errors(name, quirks="false")
        changed = {key for (_, key), error in errors.items() if error > 1e-9}
        assert changed == {"Cell temperature [K]"}

    def test_corrections_keep_other_models(self):
        assert max(get_relative_errors("lumped", quirks="false").values()) < 1e-9
