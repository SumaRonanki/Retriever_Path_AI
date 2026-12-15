@echo off
rem Re-scrapes umbc.edu, r/UMBC and the smart-search index without asking anything.
rem Windows Task Scheduler runs this (see schedule_refresh.bat). Output goes to data\runtime\refresh.log
setlocal
cd /d "%~dp0"
if not exist "data\runtime" mkdir "data\runtime"
set LOG=data\runtime\refresh.log
echo ==== Refresh started %date% %time% ==== >> "%LOG%"
".venv\Scripts\python.exe" scripts\build_kb.py >> "%LOG%" 2>&1
findstr /b /c:"REDDIT_CLIENT_ID=" .env >nul 2>nul && ".venv\Scripts\python.exe" scripts\fetch_reddit.py >> "%LOG%" 2>&1
".venv\Scripts\python.exe" scripts\build_embeddings.py >> "%LOG%" 2>&1
echo ==== Refresh finished %date% %time% ==== >> "%LOG%"
