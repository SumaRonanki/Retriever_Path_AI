@echo off
rem Sets up Windows to refresh the knowledge base automatically every 2 weeks (Sunday 3:00 AM).
rem Run it once by double-clicking. To remove it later:  schtasks /Delete /TN "RetrieverPath KB refresh" /F
setlocal
cd /d "%~dp0"
schtasks /Create /F /SC WEEKLY /MO 2 /D SUN /ST 03:00 /TN "RetrieverPath KB refresh" /TR "\"%~dp0refresh_knowledge_base.bat\""
if errorlevel 1 (
    echo Could not create the scheduled task. Try right-clicking this file and choosing "Run as administrator".
) else (
    echo Done. The knowledge base will refresh every other Sunday at 3:00 AM if your PC is on.
    echo Check data\runtime\refresh.log afterwards to see what happened.
)
pause
