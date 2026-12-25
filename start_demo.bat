@echo off
rem TerraVision AI - one-click start for Windows. Run from the project folder.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Python environment .venv not found. & pause & exit /b 1)
set HF_HUB_OFFLINE=1
echo Closing any old TerraVision servers...
taskkill /FI "WINDOWTITLE eq TerraVision API*" /T /F >nul 2>nul
taskkill /FI "WINDOWTITLE eq TerraVision UI*" /T /F >nul 2>nul
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /c:":8000 " ^| findstr LISTENING') do taskkill /PID %%p /T /F >nul 2>nul
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /c:":5173 " ^| findstr LISTENING') do taskkill /PID %%p /T /F >nul 2>nul
if not exist "frontend\node_modules" (pushd frontend & call npm ci & popd)
start "TerraVision API - keep open" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
start "TerraVision UI - keep open" cmd /k "cd frontend && npm run dev"
echo Waiting for the servers to start...
timeout /t 15 /nobreak >nul
start "" http://localhost:5173/new
