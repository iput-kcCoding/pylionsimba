from __future__ import annotations

from collections.abc import Callable, Sequence

import casadi

from pylionsimba.exceptions import ModelError
from pylionsimba.models.base_model import BaseModel
from pylionsimba.models.lionsimba import LIONSIMBA, harmonic_mean


class SeriesPack(BaseModel):
    """
    Series-connected cells that carry the same current and touch each other.

    The negative current collector of each cell is in thermal contact with the
    positive current collector of the next one.

    Parameters
    ----------
    cells : sequence of :class:`pylionsimba.LIONSIMBA`
        Cell models, one separate object per cell.
    name : str, optional
        The name of the model.
    """

    def __init__(self, cells: Sequence[LIONSIMBA], name: str = "Series pack") -> None:
        super().__init__(name)
        self.cells = list(cells)
        if not self.cells:
            raise ModelError("a pack needs at least one cell")
        if len({id(cell) for cell in self.cells}) != len(self.cells):
            raise ModelError("every cell of a pack must be a separate model object")
        for attribute in ("states", "algebraic_states", "initial_conditions", "scales"):
            setattr(self, attribute, self._merge(attribute))
        self.build()

    def _merge(self, attribute):
        return {
            f"Cell {number} {key[0].lower() if key[1].islower() else key[0]}{key[1:]}"
            "": value
            for number, cell in enumerate(self.cells, 1)
            for key, value in getattr(cell, attribute).items()
        }

    def _get_contact_heat_flux(self, left, right):
        """Heat flux [W.m-2] from one cell to the next."""
        half_n = left.param.n.L_cc / left.var_pts["x_cn"] / 2
        half_p = right.param.p.L_cc / right.var_pts["x_cp"] / 2
        distance = half_n + half_p
        conductivity = harmonic_mean(
            left.param.n.lambda_cc, right.param.p.lambda_cc, half_n / distance
        )
        T_left = left.states["Cell temperature [K]"][-1]
        T_right = right.states["Cell temperature [K]"][0]
        return conductivity * (T_left - T_right) / distance

    def build(
        self,
        operating_mode: str = "current",
        control_residual: Callable[[casadi.SX, casadi.SX], casadi.SX] | None = None,
    ) -> SeriesPack:
        """
        Assemble the equations of all cells.

        Parameters
        ----------
        operating_mode : str, optional
            "current", or "power" with the same power density in every cell.
        control_residual : callable, optional
            Function of the current density and voltage of a cell that is zero when
            the control is met.
        """
        if operating_mode == "voltage" and len(self.cells) > 1:
            raise ModelError("voltage control is only available for a single cell")
        contacts = [
            self._get_contact_heat_flux(left, right)
            for left, right in zip(self.cells[:-1], self.cells[1:], strict=True)
        ]
        inflow = [None, *contacts]
        outflow = [*(-flux for flux in contacts), None]
        for cell, flux_p, flux_n in zip(self.cells, inflow, outflow, strict=True):
            cell.build(operating_mode, control_residual, (flux_p, flux_n))
        for attribute in ("rhs", "algebraic", "residual_scales", "variables", "events"):
            setattr(self, attribute, self._merge(attribute))
        self.variables["Voltage [V]"] = sum(
            cell.variables["Voltage [V]"] for cell in self.cells
        )
        return self
