@echo off
setlocal
cd /d "%~dp0"

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if errorlevel 1 goto python_missing

if not exist ".venv\Scripts\python.exe" (
    echo Creating the local Python environment...
    py -3 -m venv .venv
    if errorlevel 1 goto setup_failed
)

.venv\Scripts\python.exe -c "import PySide6, fastapi, httpx, uvicorn; from PySide6.QtWebEngineWidgets import QWebEngineView" >nul 2>&1
if errorlevel 1 (
    echo Installing DOCTOR AI desktop dependencies. Internet is needed for first setup.
    .venv\Scripts\python.exe -m pip install -r requirements-windows.txt
    if errorlevel 1 goto setup_failed
)

.venv\Scripts\python.exe desktop\app.py
if errorlevel 1 goto launch_failed
goto finished

:python_missing
echo.
echo Python 3.10+ is required. Install Python and its py launcher, then retry.
pause
exit /b 1

:setup_failed
echo.
echo Setup failed. Install Python 3.10+ and try again.
pause
exit /b 1

:launch_failed
echo.
echo DOCTOR AI stopped with an error. Check that Ollama is installed and running.
pause
exit /b 1

:finished
endlocal
