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
# Rust toolchain is NOT installed yet; `maturin develop --release` cannot run.
#
# Scripts dir is not on PATH, so invoke modules, not entry points:
#   "$PY" -m pytest tests/ -q
#   "$PY" -m ruff check flylight tests
#   "$PY" -m mypy flylight
