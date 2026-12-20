@echo off
title StudyMate AI - Mobile Data HTTPS Tunnel
cd /d "%~dp0"

where cloudflared >nul 2>nul
if errorlevel 1 (
    echo ============================================================
    echo   Cloudflare Tunnel ^(cloudflared^) is not installed yet.
    echo ============================================================
    echo.
    echo   Install it once by running this command in PowerShell:
    echo     winget install Cloudflare.cloudflared
    echo.
    echo   Then make sure run_studymate.bat is running and re-run
    echo   this file to get an HTTPS link that works on Mobile Data!
    echo ============================================================
    pause
    exit /b 1
)

echo ============================================================
echo   Starting HTTPS Tunnel for Mobile Data ^(4G/5G^)...
echo   Keep run_studymate.bat running in another window!
echo   Copy the https://....trycloudflare.com URL onto your phone.
echo ============================================================
echo.
cloudflared tunnel --url http://localhost:8501
pause
