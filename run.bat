@echo off
setlocal EnableDelayedExpansion
title C-STGCN Prototype - Launcher

cd /d "%~dp0"
set "PYTHONPATH=%CD%"

:: Activate .venv if present, otherwise use global Python
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    set "ENV_LABEL=.venv"
) else (
    set "ENV_LABEL=System Python"
)

:MENU
cls
echo ============================================================================
echo  C-STGCN: Counterfactual Air Quality Intervention Engine
echo  Directory : %CD%
echo  Python Env: %ENV_LABEL%
echo ============================================================================
echo.
echo   [1] Launch Streamlit Policy Simulation Dashboard (app\dashboard.py)
echo   [2] Run Full Unit & Integration Test Suite (pytest -v tests)
echo   [3] Launch Jupyter Walkthrough Notebook (notebooks\policy_simulation_walkthrough.ipynb)
echo   [4] Exit
echo.
set /p CHOICE="Select an option [1-4]: "

if "%CHOICE%"=="1" goto RUN_DASHBOARD
if "%CHOICE%"=="2" goto RUN_TESTS
if "%CHOICE%"=="3" goto RUN_NOTEBOOK
if "%CHOICE%"=="4" goto END

echo.
echo [WARN] Invalid choice. Please enter 1, 2, 3, or 4.
timeout /t 2 >nul
goto MENU

:RUN_DASHBOARD
echo.
echo [INFO] Starting Streamlit Policy Simulation Dashboard ...
echo [INFO] Press Ctrl+C in this window to stop the server.
echo.
python -m streamlit run app\dashboard.py
pause
goto MENU

:RUN_TESTS
echo.
echo [INFO] Running test suite ...
echo.
python -m pytest -v tests
echo.
pause
goto MENU

:RUN_NOTEBOOK
echo.
echo [INFO] Launching Jupyter Notebook ...
echo [INFO] Press Ctrl+C in this window to stop Jupyter.
echo.
python -m jupyter notebook notebooks\policy_simulation_walkthrough.ipynb
pause
goto MENU

:END
endlocal
exit /b 0