"""Write the rows of the validation tables from ``validation/results``."""

from __future__ import annotations

import csv
from pathlib import Path

MANUAL = Path(__file__).parents[1]
RESULTS = MANUAL.parents[1] / "validation" / "results"
CHANGES = {
    "nominal": "nominal",
    "{'horizon': 5}": "5 samples",
    "{'horizon': 30}": "30 samples",
    "{'dt': 10.0, 'horizon': 30}": r"30 samples of \SI{10}{s}",
    "{'dt': 40.0, 'horizon': 8}": r"8 samples of \SI{40}{s}",
    "{'diffusivity_scale': 0.7}": r"anode diffusivity $-30\,\%$",
    "{'diffusivity_scale': 1.4}": r"anode diffusivity $+40\,\%$",
    "{'guessed_soc': 0.2}": "correct first guess",
}


def read(name: str) -> list[dict[str, str]]:
    """Return the rows of a result file."""
    with (RESULTS / f"{name}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write(name: str, rows: list[list[str]]) -> None:
    """Write table rows as LaTeX."""
    text = "".join(" & ".join(row) + " \\\\\n" for row in rows)
    (MANUAL / "tables" / f"{name}.tex").write_text(text, encoding="utf-8")


def main() -> None:
    """Create both tables."""
    rows = []
    for row in read("pybamm_dfn"):
        name = row["parameter set"].replace("_", r"\_")
        temperature = float(row["temperature max error [K]"])
        rows.append(
            [
                rf"\code{{{name}}}",
                row["thermal"],
                f"${float(row['current density [A.m-2]']):.0f}$",
                row["nodes per layer"],
                row["voltage RMSE [mV]"],
                "--" if row["thermal"] == "isothermal" else f"{temperature:.2f}",
            ]
        )
    write("pybamm_dfn", rows)
    rows = []
    for name in ("nominal", "horizon", "sample_time", "plant"):
        for row in read(f"closed_loop_{name}"):
            times = [row[f"solve time {key} [ms]"] for key in ("mean", "p99", "max")]
            rows.append(
                [
                    CHANGES[row["changed"]],
                    row["charging time [min]"],
                    row["final plant SOC"],
                    f"{float(row['max temperature [K]']):.2f}",
                    row["min plating potential [mV]"],
                    " / ".join(f"{float(value):.1f}" for value in times),
                ]
            )
    write("closed_loop", rows)


if __name__ == "__main__":
    main()
