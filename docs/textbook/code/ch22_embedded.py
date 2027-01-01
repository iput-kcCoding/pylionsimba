"""Chapter 22: the filter in C, in single and double precision, on a PC and an emulated Cortex-M7."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import time

import numpy as np

from bookutils import ROOT, panels, record, save, table
from ch18_filter import drive_profile, reduced, simulate_plant
from pylionsimba.control import ExtendedKalmanFilter

CODE, BUILD = ROOT / "code" / "c", ROOT / "build"
ARM = ["-mcpu=cortex-m7", "-mthumb", "-mfloat-abi=hard", "-ffunction-sections", "-fdata-sections"]
FPU = {"float": "-mfpu=fpv5-sp-d16", "double": "-mfpu=fpv5-d16"}
DT, n = 10.0, 360
HAS_ARM = all(map(shutil.which, ("arm-none-eabi-gcc", "qemu-system-arm")))
if not HAS_ARM:
    print("Cortex-M7 part skipped: needs gcc-arm-none-eabi, libnewlib-arm-none-eabi and qemu-system-arm")
n_x = reduced.n_states


def run(*command):
    return subprocess.run([str(c) for c in command], check=True, capture_output=True, text=True).stdout


def get_struct(real):
    """Mirror of ekf_t with the initial values of the Python filter."""
    number = {"float": ctypes.c_float, "double": ctypes.c_double}[real]
    vector = number * n_x

    class Filter(ctypes.Structure):
        _fields_ = [
            ("x", vector),
            ("P", vector * n_x),
            ("q", vector),
            ("r_voltage", number),
            ("r_model", number),
            ("r_temperature", number),
            ("one_c", number),
            ("lower", vector),
            ("upper", vector),
        ]

    e = ExtendedKalmanFilter(reduced, DT, 0.7)
    f = Filter(
        one_c=e._one_c_current,
        r_voltage=e.voltage_std**2,
        r_model=e.model_voltage_std,
        r_temperature=e.temperature_std**2,
    )
    for i in range(n_x):
        f.x[i], f.q[i], f.lower[i], f.upper[i] = e.x[i], e.process_covariance[i, i], e._lower[i], e._upper[i]
        for j in range(n_x):
            f.P[i][j] = e.covariance[i, j]
    return f, number


current = drive_profile(3, n)
plant = simulate_plant(0.9, current)
rng = np.random.default_rng(0)
voltage = plant["voltage"][:-1] + rng.normal(0, 1e-3, n)
temperature = plant["temperature"][:-1] + rng.normal(0, 0.1, n)
python = ExtendedKalmanFilter(reduced, DT, 0.7)
reference = []
for k in range(n):
    python.update(voltage[k], temperature[k], current[k - 1] if k else 0.0)
    reference.append(python.soc)
    python.predict(current[k])

estimates, rows, out = {}, [], {}
for real in ("double", "float"):
    folder = BUILD / f"c_{real}"
    source = reduced.export_c(folder, dt=DT, real=real)
    common = [f"-DEKF_N_X={n_x}", f"-I{folder}", f"-I{CODE}"]
    run("gcc", "-O2", "-shared", "-fPIC", *common, source, CODE / "ekf.c", "-lm", "-o", folder / "ekf.so")
    library = ctypes.CDLL(str(folder / "ekf.so"))
    f, number = get_struct(real)
    library.ekf_soc.restype = number
    library.ekf_predict.argtypes = [ctypes.c_void_p, number]
    library.ekf_update.argtypes = [ctypes.c_void_p, number, number, number]
    address, values = ctypes.byref(f), []
    clock = time.perf_counter()
    for k in range(n):
        library.ekf_update(address, voltage[k], temperature[k], current[k - 1] if k else 0.0)
        values.append(library.ekf_soc(address))
        library.ekf_predict(address, current[k])
        if k == 19:
            after = library.ekf_soc(address)
    host = (time.perf_counter() - clock) / n
    estimates[real] = np.array(values)
    P = np.array([list(r) for r in f.P])

    # The same source for the microcontroller, with twenty samples as constants
    suffix = "f" if real == "float" else ""
    start, _ = get_struct(real)
    text = ["#define N_SAMPLES 20"]

    def numbers(values, suffix=suffix):
        return "{" + ", ".join(f"{v:.9e}{suffix}" for v in values) + "}"

    for name, data in (("voltage", voltage), ("temperature", temperature), ("current", current)):
        text.append(f"static const casadi_real {name}[] = {numbers(data[:20])};")
    fields = [
        numbers(start.x),
        "{" + ", ".join(numbers(r) for r in start.P) + "}",
        numbers(start.q),
        *(f"{v:.9e}{suffix}" for v in (start.r_voltage, start.r_model, start.r_temperature, start.one_c)),
        numbers(start.lower),
        numbers(start.upper),
    ]
    text.append("#define FILTER_INIT {" + ", ".join(fields) + "}")
    (folder / "test_data.h").write_text("\n".join(text) + "\n")
    single = ["-fsingle-precision-constant", "-include", "tgmath.h"]
    builds = (("-Os", []), ("-O2", [])) if real == "double" else (("-Os", []), ("-Os", single), ("-O2", single))
    for level, extra in builds if HAS_ARM else ():
        image = folder / f"ekf{level}{len(extra)}.elf"
        run(
            "arm-none-eabi-gcc",
            *ARM,
            FPU[real],
            level,
            *extra,
            *common,
            source,
            CODE / "ekf.c",
            CODE / "main.c",
            "-T",
            CODE / "an500.ld",
            "-nostartfiles",
            "--specs=rdimon.specs",
            "-Wl,--gc-sections",
            "-lm",
            "-o",
            image,
        )
        answer = run(
            "timeout",
            60,
            "qemu-system-arm",
            "-M",
            "mps2-an500",
            "-cpu",
            "cortex-m7",
            "-nographic",
            "-icount",
            "shift=0",
            "-semihosting-config",
            "enable=on,target=native",
            "-kernel",
            image,
        )
        soc, update, predict = re.search(r"soc ([\d.]+) update (\d+) predict (\d+)", answer).groups()
        objects = []
        for file in (source, CODE / "ekf.c"):
            objects.append(folder / f"{file.stem}{level}{len(extra)}.o")
            run("arm-none-eabi-gcc", *ARM, FPU[real], level, *extra, *common, "-c", file, "-o", objects[-1])
        sizes = [list(map(int, line.split()[:3])) for line in run("arm-none-eabi-size", *objects).splitlines()[1:]]
        flash, ram = sum(s[0] + s[1] for s in sizes) / 1024, sum(s[1] + s[2] for s in sizes) / 1024
        ram += ctypes.sizeof(start) / 1024
        total = int(update) + int(predict)
        out[f"{real} {level}{' single' if extra else ''}"] = {
            "soc": float(soc),
            "host_soc": after,
            "update": int(update),
            "predict": int(predict),
            "flash": flash,
            "ram": ram,
        }
        rows.append(
            [
                real + (", single constants" if extra else ""),
                rf"\texttt{{{level}}}",
                f"{flash:.0f}",
                f"{ram:.1f}",
                f"{int(update) / 1e3:.0f}",
                f"{int(predict) / 1e3:.0f}",
                f"{total / 480e3:.1f}",
            ]
        )
    out[real] = {
        "host_us": 1e6 * host,
        "largest_difference": np.abs(estimates[real] - reference).max(),
        "smallest_eigenvalue": np.linalg.eigvalsh(P).min(),
        "error": np.abs(estimates[real] - plant["soc"][:-1])[60:].max(),
    }
if HAS_ARM:
    table("embedded", rows)
figure, (axis,) = panels(1, columns=1, height=1.9)
minutes = DT * np.arange(n) / 60
for real, color in (("double", "#257de0"), ("float", "#f47230")):
    axis.semilogy(
        minutes, 100 * np.maximum(np.abs(estimates[real] - reference), 1e-16), label=f"C, {real}", color=color
    )
axis.set(title="Difference of the state of charge from the Python filter [percentage points]", xlabel="Time [min]")
axis.legend(ncols=2)
save(figure, "embedded")
if HAS_ARM:
    record("ch22_embedded", **out)
