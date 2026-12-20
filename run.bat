@echo off
title The Control Tower
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.11 or newer from https://www.python.org
    echo and tick "Add Python to PATH" during installation.
    pause
    exit /b 1
)

python -c "import streamlit, pandas, numpy, plotly; v = streamlit.__version__.split('.'); assert (int(v[0]), int(v[1])) >= (1, 68)" >nul 2>nul
if errorlevel 1 (
    echo Installing required packages. This is only needed once...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installation failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

echo Starting the dashboard. Your browser will open automatically.
echo Close this window to stop it.
python -m streamlit run app.py %*
pause
