from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import casadi
import numpy as np
import numpy.typing as npt

from pylionsimba.models.base_model import BaseModel


@dataclass
class State:
    """
    Differential state ``x`` and algebraic state ``z`` at one instant.
    """

    x: npt.NDArray[np.float64]
    z: npt.NDArray[np.float64]


class ProcessedVariable:
    """
    Values of a model variable over time.

    Calling the object interpolates linearly in time.

    Parameters
    ----------
    t : numpy.ndarray
        Times [s] of the entries.
    entries : numpy.ndarray
        Values of shape ``(n_t,)`` for scalars and ``(n_nodes, n_t)`` for fields.
    """

    def __init__(
        self, t: npt.NDArray[np.float64], entries: npt.NDArray[np.float64]
    ) -> None:
        self.t = t
        self.entries = entries

    @property
    def data(self) -> npt.NDArray[np.float64]:
        """Same as ``entries``."""
        return self.entries

    def __call__(self, t: npt.ArrayLike) -> npt.NDArray[np.float64]:
        if self.entries.ndim == 1:
            return np.interp(t, self.t, self.entries)
        return np.array([np.interp(t, self.t, row) for row in self.entries])


class Solution:
    """
    Result of a simulation. Variables are evaluated when first accessed.

    Parameters
    ----------
    model : :class:`pylionsimba.models.base_model.BaseModel`
        Model that was solved.
    functions : dict
        CasADi functions of ``(x, z)``, keyed by variable name.
    t, x, z : numpy.ndarray
        Times [s], and states with one row per time.
    termination : str
        "final time", or the event or failure that stopped the simulation.
    solve_time : float
        Wall-clock time [s].
    """

    def __init__(
        self,
        model: BaseModel,
        functions: dict[str, casadi.Function],
        t: npt.NDArray[np.float64],
        x: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        termination: str,
        solve_time: float,
    ) -> None:
        self.model = model
        self._functions = functions
        self.t = t
        self.x = x
        self.z = z
        self.termination = termination
        self.solve_time = solve_time
        self._variables: dict[str, ProcessedVariable] = {}

    def __getitem__(self, name: str) -> ProcessedVariable:
        if name not in self._functions:
            raise KeyError(f"'{name}' not found, choose from {self.variable_names}")
        if name not in self._variables:
            function = self._functions[name].map(self.t.size)
            entries = np.asarray(function(self.x.T, self.z.T))
            if entries.shape[0] == 1:
                entries = entries[0]
            self._variables[name] = ProcessedVariable(self.t, entries)
        return self._variables[name]

    def __add__(self, other: Solution) -> Solution:
        """Append a later solution, whose first point repeats the last one here."""
        t = np.concatenate([self.t, other.t[1:] - other.t[0] + self.t[-1]])
        x = np.concatenate([self.x, other.x[1:]])
        z = np.concatenate([self.z, other.z[1:]])
        solve_time = self.solve_time + other.solve_time
        return Solution(
            self.model, self._functions, t, x, z, other.termination, solve_time
        )

    @property
    def variable_names(self) -> list[str]:
        """Names that can be used to index the solution."""
        return list(self._functions)

    @property
    def first_state(self) -> State:
        """State at the first time."""
        return State(self.x[0].copy(), self.z[0].copy())

    @property
    def last_state(self) -> State:
        """State at the last time, for use as an initial state."""
        return State(self.x[-1].copy(), self.z[-1].copy())

    def save_mat(self, filename: str | Path, variables: list[str]) -> None:
        """
        Write variables to a MATLAB file.

        Names become valid MATLAB identifiers, for example ``Voltage__V``. The struct
        ``names`` maps them back.

        Parameters
        ----------
        filename : str or Path
            Output file.
        variables : list of str
            Names of the variables to save.
        """
        from scipy.io import savemat

        contents: dict = {"t": self.t}
        names = {}
        for name in variables:
            key = "".join(c if c.isalnum() else "_" for c in name).strip("_")[:63]
            if key in names:
                raise ValueError(f"variable names '{names[key]}' and '{name}' collide")
            names[key] = name
            contents[key] = self[name].entries
        savemat(
            filename, {**contents, "names": names}, long_field_names=True, oned_as="row"
        )
