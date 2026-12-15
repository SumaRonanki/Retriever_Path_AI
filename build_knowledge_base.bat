@echo off
setlocal
cd /d "%~dp0"
echo RetrieverPath AI - build the UMBC knowledge base
if not exist ".venv\Scripts\python.exe" (
    echo Run start_windows.bat once first so the virtual environment exists.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
echo.
echo Step 1/3: crawling public umbc.edu pages and PDFs (this can take 30-90 minutes)...
".venv\Scripts\python.exe" scripts\build_kb.py %*
echo.
echo Step 2/3: importing r/UMBC threads (skipped if REDDIT_CLIENT_ID is not set in .env)...
findstr /b /c:"REDDIT_CLIENT_ID=" .env >nul 2>nul && ".venv\Scripts\python.exe" scripts\fetch_reddit.py
echo.
echo Step 3/3: building smart (meaning-based) search with Gemini embeddings...
".venv\Scripts\python.exe" scripts\build_embeddings.py
echo.
echo Done. Restart the app (start_windows.bat) to use the new knowledge base.
pause
