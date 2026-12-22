@echo off
setlocal
REM Build the CUDA variant in its own .venv-gpu, with the exact versions in requirements-gpu.txt.
REM The first run downloads the dependencies (several GB).

cd /d "%~dp0"

if exist .venv-gpu goto :install
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" || goto :wrong_python
echo [build_gpu] Creating virtualenv...
python -m venv .venv-gpu || goto :err

:install
call .venv-gpu\Scripts\activate.bat || goto :err
echo [build_gpu] Installing pinned dependencies...
python -m pip install -r requirements-gpu.txt || goto :err

set "BUILD_VARIANT=gpu"
echo [build_gpu] Running PyInstaller...
pyinstaller --noconfirm app.spec || goto :err

echo.
echo [build_gpu] Done. Output: dist\SCCargoOptimizer-gpu\SCCargoOptimizer.exe
goto :eof

:wrong_python
echo [build_gpu] Python 3.11 is required, because the pinned versions were tested with it.

:err
echo [build_gpu] FAILED.
exit /b 1
