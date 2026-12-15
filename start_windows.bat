@echo off
setlocal
cd /d "%~dp0"
echo RetrieverPath AI - Windows launcher
echo.
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo Could not create a Python virtual environment. Please install Python 3.11+ and try again.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check internet connection, Python version, and terminal error.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 (
    echo The app could not start. Check the terminal output above.
    pause
    exit /b 1
)
