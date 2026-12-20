@echo off
title StudyMate AI - Mobile App Installer (HTTPS + PWA)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found in %~dp0
    pause
    exit /b 1
)

where cloudflared >nul 2>nul
if errorlevel 1 (
    echo [ERROR] cloudflared not found. Install it with:
    echo   winget install Cloudflare.cloudflared
    pause
    exit /b 1
)

echo ============================================================
echo   StudyMate AI - 1-Click Mobile App Mode (Android / iPhone)
echo ============================================================
echo   1. Starting StudyMate AI PWA Server on port 8501...

".venv\Scripts\python.exe" -c "import urllib.request, sys; r=urllib.request.urlopen('http://127.0.0.1:8501/manifest.json', timeout=1); sys.exit(0 if r.status==200 and 'StudyMate AI' in r.read().decode('utf-8','ignore') else 1)" 2>nul
if errorlevel 1 (
    REM Free port 8501 if an older non-PWA Streamlit instance is running
    for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501 " ^| findstr "LISTENING"') do taskkill /F /PID %%a >nul 2>nul
    start "StudyMate AI Server" /min cmd /c ""%~dp0.venv\Scripts\python.exe" "%~dp0pwa_proxy.py""
    ".venv\Scripts\python.exe" -c "import urllib.request, time; exec('for _ in range(50):\n try:\n  with urllib.request.urlopen(\"http://127.0.0.1:8501/manifest.json\", timeout=1) as r:\n   if r.status==200: break\n except Exception:\n  time.sleep(0.35)')"
)

echo   2. Launching secure HTTPS tunnel for Mobile App Install...
echo.
echo   HOW TO INSTALL ON YOUR PHONE (works on Wi-Fi AND Mobile Data):
echo   - Copy the https://....trycloudflare.com link printed below.
echo   - Open it in Chrome (Android) or Safari (iPhone).
echo   - Android: Tap menu (3 dots) -> "Install app" (or "Add to Home screen").
echo   - iPhone : Tap Share -> "Add to Home Screen".
echo ============================================================
echo.

cloudflared tunnel --url http://localhost:8501
pause
