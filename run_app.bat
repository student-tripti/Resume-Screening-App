@echo off
echo ========================================
echo    Resume Screening App Launcher
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python from https://python.org
    pause
    exit /b 1
)

echo Python found!
echo.

REM Check if virtual environment exists
if exist "venv" (
    echo Activating virtual environment...
    call venv\Scripts\activate
) else (
    echo No virtual environment found. Using system Python.
)

REM Install requirements if needed
echo Checking dependencies...
pip install -r requirements.txt --quiet

REM Check if model exists
if not exist "model\resume_model.joblib" (
    echo.
    echo Model not found! Training model first...
    echo This may take a few minutes...
    python train_model.py
    if errorlevel 1 (
        echo ERROR: Model training failed!
        pause
        exit /b 1
    )
)

REM Run the app
echo.
echo Starting Resume Screening App...
echo.
echo The app will open in your default web browser.
echo Press Ctrl+C to stop the app.
echo.

streamlit run app.py

pause