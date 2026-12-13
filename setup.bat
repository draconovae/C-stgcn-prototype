@echo off
setlocal EnableDelayedExpansion
title C-STGCN Prototype - Setup and Verification

cd /d "%~dp0"
echo ============================================================================
echo  C-STGCN: Counterfactual Air Quality Intervention Engine - Setup
echo  Directory: %CD%
echo ============================================================================
echo.

:: 1. Check Python availability
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not found in PATH.
    echo Please install Python 3.10+ and re-run setup.bat.
    pause
    exit /b 1
)
for /f "tokens=*" %%i in ('python --version') do echo [OK] Found %%i

:: 2. Create virtual environment if it does not exist
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
) else (
    echo [OK] Existing virtual environment found in .venv.
)

:: 3. Activate virtual environment and upgrade pip
call ".venv\Scripts\activate.bat"
echo [INFO] Upgrading pip ...
python -m pip install --upgrade pip --quiet

:: 4. Install requirements
if exist "requirements.txt" (
    echo [INFO] Installing dependencies from requirements.txt ...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check requirements.txt or network access.
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed successfully.
) else (
    echo [WARN] requirements.txt not found. Skipping package installation.
)

:: 5. Ensure required local data and cache directories exist
if not exist "data\raw\era5_met" mkdir "data\raw\era5_met"
if not exist "data\raw\sentinel5p" mkdir "data\raw\sentinel5p"
if not exist "data\processed" mkdir "data\processed"
if not exist "tests\__init__.py" type nul > "tests\__init__.py"

:: 6. Run test suite to verify installation
echo.
echo [INFO] Running unit and integration test suite ...
set "PYTHONPATH=%CD%"
python -m pytest -v tests
if errorlevel 1 (
    echo.
    echo [ERROR] One or more tests failed. Please review the output above.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo  [SUCCESS] Setup and verification complete! Run run.bat to start the app.
echo ============================================================================
pause
endlocal