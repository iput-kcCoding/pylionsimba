"""Shared helpers of the scripts of the book: figure style and stored results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybamm

import pylionsimba

ROOT = Path(__file__).parents[1]
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTE = "#22303c", "#6b7780"
WIDTH = 6.3  # text width [inch]

ONE_C = 29.23
VOLTAGE = "Voltage [V]"
SOC = "State of charge"
TEMPERATURE = "Cell temperature [K]"
C_E = "Electrolyte concentration [mol.m-3]"
PHI_E = "Electrolyte potential [V]"
PLATING = "Negative electrode surface potential difference at separator interface [V]"
# Corrected equations with resolved particles, the reference settings of the book
CORRECTED = {
    "particle": "Fickian diffusion",
    "particle mesh": "Chebyshev",
    "edge values": "extrapolated",
    "MATLAB quirks": "false",
}

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "font.size": 8,
        "font.family": "sans-serif",
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, YELLOW]),
        "axes.edgecolor": "#b4bbc0",
        "axes.labelcolor": INK,
        "axes.titlesize": 8,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e9eb",
        "grid.linewidth": 0.6,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
    }
)


def save(figure, name: str) -> None:
    """Write a figure as PDF into the folder of the book."""
    figure.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def record(name: str, **values) -> None:
    """Store and print the numbers that the text quotes."""

    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [plain(v) for v in value]
        return value.item() if isinstance(value, np.generic) else value

    text = json.dumps(plain(values), indent=1)
    (ROOT / "results" / f"{name}.json").write_text(text + "\n")
    print(name, text)


def table(name: str, rows: list[list[str]]) -> None:
    """Write the body of a LaTeX table."""
    lines = [" & ".join(row) + r" \\" for row in rows]
    (ROOT / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def get_values(soc: float = 0.8551, name: str = "Torchio2016", **changes):
    """Parameter set at a state of charge, with changed values."""
    values = pylionsimba.set_initial_soc(pybamm.ParameterValues(name), soc)
    values.update(changes)
    return values


def mesh(points: int, radial: int = 12) -> dict[str, int]:
    """Equal number of nodes in the electrodes and the separator."""
    names = {"x_p": points, "x_s": points, "x_n": points}
    return {**names, "r_p": radial, "r_n": radial}


def panels(count: int, height: float = 1.9, columns: int = 2, **options):
    """Figure with a flat list of axes."""
    rows = -(-count // columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(WIDTH, height * rows + 0.2),
        squeeze=False,
        layout="constrained",
        **options,
    )
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, list(axes.flat[:count])


def positions(model) -> np.ndarray:
    """Cell centres from the positive to the negative current collector [um]."""
    return 1e6 * (np.cumsum(model.widths) - model.widths / 2)


def rms(values) -> float:
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))
