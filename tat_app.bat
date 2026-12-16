@echo off
rem Tat han app Residency Book (server Streamlit cong 8765 va JupyterLab cong 8866).
powershell -NoProfile -ExecutionPolicy Bypass -Command "foreach ($p in 8765, 8866) { Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { taskkill.exe /PID $_.OwningProcess /T /F | Out-Null } }"
echo Da tat app. Lan mo sau se khoi dong lai tu dau.
timeout /t 3 >nul
