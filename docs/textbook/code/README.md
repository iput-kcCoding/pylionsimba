# Scripts of the book

Each script reproduces the figures, tables and numbers of one or more chapters, and
writes them to `figures/`, `tables/` and `results/`.

```bash
pip install "pylionsimba[plot]"
cd code
python ch01_first.py
./run_all.sh                # all chapters, about 8 minutes on a server with 4 cores
python d_solutions.py       # numbers in the solutions of the exercises
```

- `bookutils.py` and `closed_loop.py` are shared by several scripts.
- `# snippet:` blocks are printed by the LaTeX source.
- `ch18_filter.py` and later scripts save generated code in `build/`.
- `c/` holds the Kalman filter in C with a test program for an emulated Cortex-M7.

`ch20_closed_loop.py`, `ch21_solvers.py` and `d_solutions.py` need acados. `ch22_embedded.py` needs
`gcc`. Its Cortex-M7 part is skipped unless these packages of Ubuntu are installed:
`gcc-arm-none-eabi`, `libnewlib-arm-none-eabi` and `qemu-system-arm`. The book itself: `latexmk -pdf main.tex`.
Times in the results depend on the computer.
