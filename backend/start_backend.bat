@echo off
echo Stopping any existing backend processes...
taskkill /F /IM python.exe /FI "WINDOWTITLE eq *uvicorn*" 2>nul

echo Starting backend server...
python -m uvicorn main:app --reload --port 8000

pause
