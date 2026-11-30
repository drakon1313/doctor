@echo off
setlocal
cd /d "%~dp0"

where node >nul 2>&1
if errorlevel 1 goto node_missing
for /f "delims=" %%i in ('where node') do if not defined NODE_EXE set "NODE_EXE=%%i"

where corepack >nul 2>&1
if errorlevel 1 goto node_missing

call corepack pnpm install --frozen-lockfile
if errorlevel 1 goto setup_failed

call corepack pnpm build
if errorlevel 1 goto setup_failed
if not exist ".next\standalone\server.js" goto frontend_missing

if exist "desktop\web" rmdir /s /q "desktop\web"
mkdir "desktop\web"
robocopy ".next\standalone" "desktop\web" /E /NFL /NDL /NJH /NJS /NP
if errorlevel 8 goto setup_failed
if not exist "desktop\web\.next" mkdir "desktop\web\.next"
robocopy ".next\static" "desktop\web\.next\static" /E /NFL /NDL /NJH /NJS /NP
if errorlevel 8 goto setup_failed
if exist "public" robocopy "public" "desktop\web\public" /E /NFL /NDL /NJH /NJS /NP
if errorlevel 8 goto setup_failed

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 goto setup_failed
)

.venv\Scripts\python.exe -m pip install -r requirements-windows.txt pyinstaller
if errorlevel 1 goto setup_failed

.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --windowed --onedir --paths backend --collect-submodules doctor_ai --add-data "desktop\web;web" --add-binary "%NODE_EXE%;node" --name DoctorAI --distpath desktop\dist --workpath desktop\build --specpath desktop desktop\app.py
if errorlevel 1 goto setup_failed

echo.
echo Finished: desktop\dist\DoctorAI\DoctorAI.exe
echo Distribute the complete desktop\dist\DoctorAI folder. It contains the local web UI, Python service, Qt runtime, and Node runtime.
pause
endlocal
exit /b 0

:node_missing
echo.
echo Node.js 20+ with Corepack is required to build the embedded Next.js interface.
pause
exit /b 1

:frontend_missing
echo.
echo The standalone Next.js server was not generated. Check the build output above.
pause
exit /b 1

:setup_failed
echo.
echo Build failed. Check the output above and confirm Python 3.10+, Node.js 20+, and Corepack are installed.
pause
exit /b 1
