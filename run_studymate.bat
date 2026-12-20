@echo off
title StudyMate AI - Direct Launcher (PWA Ready)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found in %~dp0
    pause
    exit /b 1
)

echo ============================================================
echo   StudyMate AI - Direct Launcher (Desktop + Mobile PWA)
echo ============================================================

".venv\Scripts\python.exe" -c "import urllib.request, sys; r=urllib.request.urlopen('http://127.0.0.1:8501/manifest.json', timeout=1); sys.exit(0 if r.status==200 and 'StudyMate AI' in r.read().decode('utf-8','ignore') else 1)" 2>nul
if not errorlevel 1 (
    echo   StudyMate AI PWA server is already running! Opening browser...
    start "" "http://localhost:8501"
    exit /b 0
)

echo   Desktop URL     : http://localhost:8501
".venv\Scripts\python.exe" -c "import utils; print(f'  Mobile (Wi-Fi)  : http://{utils.get_local_ip()}:8501')" 2>nul
echo   Opening browser automatically once server is ready...
echo ============================================================

start "" /b ".venv\Scripts\python.exe" -c "import socket, time, webbrowser; exec('for _ in range(40):\n s=socket.socket()\n ok=(s.connect_ex((\"127.0.0.1\",8501))==0)\n s.close()\n if ok: break\n time.sleep(0.35)'); webbrowser.open('http://localhost:8501')"
".venv\Scripts\python.exe" pwa_proxy.py
pause
