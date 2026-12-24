"""Compile the exported reduced model for a Cortex-M7 and report its memory use."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from run_validation import write_table

import pylionsimba

FLAGS = ["-mcpu=cortex-m7", "-mthumb", "-mfloat-abi=hard", "-ffunction-sections"]
FPU = {"float": "-mfpu=fpv5-sp-d16", "double": "-mfpu=fpv5-d16"}
FUNCTIONS = ("step", "outputs", "step_sensitivity", "outputs_sensitivity")


def get_work_size(source, name):
    """Entries of the integer and real work arrays, from the generated file."""
    body = re.search(rf"int {name}_work\(.*?\n}}", source, re.DOTALL).group()
    return [
        int(re.search(rf"\*{key} = (\d+)", body).group(1)) for key in ("sz_iw", "sz_w")
    ]


def main():
    model = pylionsimba.ReducedModel("Torchio2016")
    rows = []
    for real, size in (("float", 4), ("double", 8)):
        with tempfile.TemporaryDirectory() as directory:
            source = model.export_c(directory, dt=10.0, real=real)
            objects = Path(directory) / "reduced_model.o"
            command = ["arm-none-eabi-gcc", *FLAGS, FPU[real], "-Os", "-c"]
            subprocess.run([*command, str(source), "-o", str(objects)], check=True)
            output = subprocess.run(
                ["arm-none-eabi-size", str(objects)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            text, data, bss = map(int, output.splitlines()[1].split()[:3])
            work = [get_work_size(source.read_text(), name)[1] for name in FUNCTIONS]
        rows.append(
            {
                "real type": real,
                "flags": " ".join([*FLAGS, FPU[real], "-Os"]),
                "flash, code and constants [kB]": round((text + data) / 1024, 1),
                "static RAM [kB]": round((data + bss) / 1024, 1),
                "largest work array [kB]": round(max(work) * size / 1024, 1),
                "work array of step only [kB]": round(work[0] * size / 1024, 1),
            }
        )
    write_table("embedded_footprint", rows)


if __name__ == "__main__":
    main()
