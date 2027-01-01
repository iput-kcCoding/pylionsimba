"""Export the reduced model to C and compile it."""

from __future__ import annotations

import shutil
import subprocess

import pylionsimba

model = pylionsimba.ReducedModel("Torchio2016")
source = model.export_c("generated", dt=10.0, real="float")
print("Substeps of 10 s:", model.get_substeps(10.0))
print(sorted(path.name for path in source.parent.iterdir()))
compiler = shutil.which("gcc")
flags = ["-std=c11", "-O2", "-fsingle-precision-constant", "-include", "tgmath.h"]
subprocess.run([compiler, *flags, "-c", source, "-o", "generated/model.o"], check=True)
print("compiled")
