@echo off
REM Double-click entry point for FruitFlyLight.
REM
REM Delegates to start.py, which does the preflight checks and then launches
REM the worker (and the UI dev server, if ui/app is set up).
REM
REM The interpreter is the fly6 conda env; see .claude\suggested_py_env.md.
REM Override by setting FLYLIGHT_PYTHON before running this.

setlocal
cd /d "%~dp0"

if "%FLYLIGHT_PYTHON%"=="" (
    set "FLYLIGHT_PYTHON=C:\Users\USER\miniconda3\envs\fly6\python.exe"
)

if not exist "%FLYLIGHT_PYTHON%" (
    echo.
    echo Interpreter not found: %FLYLIGHT_PYTHON%
    echo Set FLYLIGHT_PYTHON to a Python 3.12 interpreter and try again.
    echo.
    pause
    exit /b 1
)

"%FLYLIGHT_PYTHON%" start.py %*

REM Keep the window open when double-clicked so the preflight table is readable.
echo.
pause
