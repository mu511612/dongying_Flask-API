@echo off
cd /d "%~dp0.."
py -3.11 --version >nul 2>&1 || (echo Python 3.11 launcher not found. Install Python 3.11 with py launcher. & exit /b 1)
py -3.11 -m venv .venv-api || exit /b 1
rem pin typing-extensions 4.15.0 first: 4.16.0 metadata breaks pip 23 resolver with the torch CPU index
.venv-api\Scripts\python -m pip install typing-extensions==4.15.0 || exit /b 1
.venv-api\Scripts\python -m pip install --timeout 120 --retries 5 torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
.venv-api\Scripts\python -m pip install -r environments\requirements-api.txt || exit /b 1
py -3.11 -m venv .venv-comsol || exit /b 1
.venv-comsol\Scripts\python -m pip install -r environments\requirements-comsol.txt || exit /b 1
