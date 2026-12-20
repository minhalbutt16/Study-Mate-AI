@echo off
echo Opening Windows Firewall TCP port 8501 for Mobile Wi-Fi access...
netsh advfirewall firewall delete rule name="StudyMate AI (Port 8501)" >nul 2>nul
netsh advfirewall firewall add rule name="StudyMate AI (Port 8501)" dir=in action=allow protocol=TCP localport=8501 profile=private,domain
if errorlevel 1 (
    echo [TIP] Please right-click this file and select "Run as administrator".
) else (
    echo [OK] Port 8501 is now open for phones on your Wi-Fi!
)
pause
