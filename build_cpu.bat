@echo off
setlocal
REM Build the CPU-only variant in its own .venv-cpu, with the exact versions in requirements-cpu.txt.
REM The first run downloads the dependencies (a few minutes).

cd /d "%~dp0"

if exist .venv-cpu goto :install
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" || goto :wrong_python
echo [build_cpu] Creating virtualenv...
python -m venv .venv-cpu || goto :err

:install
call .venv-cpu\Scripts\activate.bat || goto :err
echo [build_cpu] Installing pinned dependencies...
python -m pip install -r requirements-cpu.txt || goto :err

set "BUILD_VARIANT=cpu"
echo [build_cpu] Running PyInstaller...
pyinstaller --noconfirm app.spec || goto :err

echo.
echo [build_cpu] Done. Output: dist\SCCargoOptimizer-cpu\SCCargoOptimizer.exe
goto :eof

:wrong_python
echo [build_cpu] Python 3.11 is required, because the pinned versions were tested with it.

:err
echo [build_cpu] FAILED.
exit /b 1
