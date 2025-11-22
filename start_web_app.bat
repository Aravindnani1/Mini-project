@echo off
echo ========================================
echo IMAGE FORGERY DETECTION WEB APP
echo ========================================
echo.
echo Starting Flask server...
echo.
echo Access the application at:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.

cd /d %~dp0
.venv\Scripts\python.exe src\web_app.py

pause
