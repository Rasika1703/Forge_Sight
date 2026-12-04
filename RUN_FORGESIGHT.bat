    @echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\\Scripts\\python.exe" (
    echo Creating Python virtual environment...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required. Install Python 3.12 and try again.
        pause
        exit /b 1
    )
)

echo Installing ForgeSight frontend dependencies...
".venv\\Scripts\\python.exe" -m pip install --upgrade pip
".venv\\Scripts\\python.exe" -m pip install -r frontend\\requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency installation failed. Check the messages above.
    pause
    exit /b 1
)

echo.
echo Starting ForgeSight...
".venv\\Scripts\\python.exe" -m streamlit run frontend\\app.py
pause
