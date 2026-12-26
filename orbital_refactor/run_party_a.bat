@echo off
setlocal
cd /d "%~dp0"

if defined PYTHON_EXE (
    set "PARTY_A_PYTHON=%PYTHON_EXE%"
) else if exist ".venv\Scripts\python.exe" (
    set "PARTY_A_PYTHON=.venv\Scripts\python.exe"
) else (
    set "PARTY_A_PYTHON=python"
)

"%PARTY_A_PYTHON%" "%~dp0run_party_a_fixed.py"
exit /b %ERRORLEVEL%
