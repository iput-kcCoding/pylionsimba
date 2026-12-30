"""Plot helper of the examples."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"
# Colors that stay distinct with color-vision deficiency, with a line style each
STYLES = (("#0072B2", "-"), ("#D55E00", "--"), ("#009E73", "-."))
TEXT = "#333333"


def plot_panels(panels, name=None, xlabel="Time [min]"):
    """
    Draw stacked panels, and save them as PDF and PNG if a name is given.

    Parameters
    ----------
    panels : list of tuple
        ``(ylabel, curves)`` or ``(ylabel, curves, limit)`` per panel, where ``curves``
        maps a label to ``(x, y)`` and ``limit`` draws a horizontal line.
    name : str, optional
        File name without extension. Without it the figure stays open, so that a
        notebook shows it.
    xlabel : str, optional
        Label of the shared horizontal axis.
    """
    columns = 1 if len(panels) == 1 else 2
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.6 * columns, 2.4 * rows + 0.4),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (ylabel, curves, *limit) in zip(axes.flat, panels, strict=False):
        for (label, (x, y)), (color, style) in zip(
            curves.items(), STYLES[: len(curves)], strict=True
        ):
            ax.plot(x, y, color=color, linestyle=style, linewidth=1.6, label=label)
        if limit:
            ax.axhline(limit[0], color=TEXT, linewidth=0.8, linestyle=":")
        ax.set_ylabel(ylabel, color=TEXT)
        ax.ticklabel_format(useOffset=False)
        ax.grid(color="#E5E5E5", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, color=TEXT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    if name is None:
        return
    FIGURES.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{extension}", dpi=200)
    plt.close(fig)


def get_curves(solutions, variable, node=None):
    """Curves of one variable, over minutes, for a dictionary of solutions."""
    curves = {}
    for label, solution in solutions.items():
        entries = solution[variable].entries
        curves[label] = (solution.t / 60, entries if node is None else entries[node])
    return curves
