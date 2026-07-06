@echo off
REM Customer Segment Intelligence - Quick Setup for Windows

echo.
echo ========================================
echo Customer Segment Intelligence Setup
echo ========================================
echo.

echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.8 or later.
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Python found.

echo.
echo Installing required packages from requirements.txt...
echo.

pip install -r requirements.txt

if errorlevel 1 (
    echo ERROR: Failed to install packages.
    pause
    exit /b 1
)

echo.
echo All packages installed successfully.
echo.
echo ========================================
echo Launching Customer Segment Intelligence...
echo ========================================
echo.

streamlit run app.py

pause
