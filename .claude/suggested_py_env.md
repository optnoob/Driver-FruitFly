cd /c/Users/USER/Documents/_code/FruitFlyLight
PY=/c/Users/USER/miniconda3/envs/fly6/python.exe

# fly6 = conda clone of `rag` (Python 3.12.9), created 2026-11-27.
# Cloned rather than reused so installing gymnasium / highway-env does not
# disturb the RAG env.
#
# Installed: numpy 2.3.5, pandas, scipy, pyarrow, PIL, loguru,
#            gymnasium 1.4.0, highway-env 1.12.1, websockets,
#            pytest, ruff, mypy, and `pip install -e . --no-deps`.
#
# GOTCHA (hit 2026-11-28): `conda create --clone` silently downgraded numpy
# 2.3.5 -> 1.26.4, because rag's numpy was pip-installed and the clone restored
# the conda-recorded version. pandas and scipy are built against numpy 2.x, so
# `import pandas` died with "numpy._core.multiarray failed to import".
# Fix if it recurs:  "$PY" -m pip install "numpy==2.3.5"
#
# GOTCHA: do NOT set SDL_VIDEODRIVER=dummy. highway-env's
# GrayscaleObservation renders through its own offscreen EnvViewer, and that
# variable makes every observation all-zero with no error at all.
#
# kernel/ (Rust) pins abi3-py312, which matches this interpreter.
# Rust 1.100.1 IS installed and flylight_kernel is built - see the Rust section
# at the bottom of this file.
#
# Scripts dir is not on PATH, so invoke modules, not entry points:
#   "$PY" -m pytest tests/ -q
#   "$PY" -m ruff check flylight tests
#   "$PY" -m mypy flylight

# --- Rust kernel (built 2026-11-28) ---------------------------------------
export PATH="$PATH:/c/Users/USER/.cargo/bin"
export PYO3_PYTHON="C:\Users\USER\miniconda3\envs\fly6\python.exe"
export CONDA_PREFIX="C:\Users\USER\miniconda3\envs\fly6"
cd kernel && "$PY" -m maturin develop --release
#
# rust-toolchain.toml pins stable-x86_64-pc-windows-gnu. The default msvc
# toolchain CANNOT link here: no Visual Studio C++ build tools, and rustc picks
# up Git's `link` utility instead of MSVC's link.exe.
#
# maturin needs CONDA_PREFIX (it refuses to run without a detected env) and
# PYO3_PYTHON (pyo3-build-config reports "no Python 3.x interpreter found").
#
# cargo test --lib  runs the 7 Rust unit tests.
