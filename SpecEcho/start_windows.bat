@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo       SPECECHO 4.3.2 - LOCAL STARTUP
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
  set PYTHON=python
) else (
  set PYTHON=py -3
)
if not exist ".venv\Scripts\python.exe" (
  echo [SETUP] Creating virtual environment...
  %PYTHON% -m venv .venv
  if errorlevel 1 goto fail
)
call .venv\Scripts\activate.bat
if errorlevel 1 goto fail
echo [SETUP] Checking / installing dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo [START] Launching SpecEcho at http://127.0.0.1:5000
python app.py
goto end
:fail
echo.
echo Startup failed. Check Python installation, dependency access and camera/audio drivers.
pause
:end
endlocal
