@echo off
setlocal

set VENV_DIR=.venv
set ACTIVATE=%VENV_DIR%\Scripts\activate.bat
set REQUIREMENTS=requirements.txt
set SCRIPT=mt5_scalper.py
set INSTALL_FLAG=.venv\installed.lock

if exist "%ACTIVATE%" (
    echo Activating virtual environment...
    call "%ACTIVATE%"
) else (
    echo Virtual environment not found. Creating...
    python -m venv "%VENV_DIR%"
    if exist "%ACTIVATE%" (
        call "%ACTIVATE%"
    ) else (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

if not exist "%INSTALL_FLAG%" (
    echo Installing packages...
    pip install --upgrade pip
    pip install -r "%REQUIREMENTS%"
    if %errorlevel% neq 0 (
        echo ERROR: Package installation failed.
        pause
        exit /b 1
    )
    echo.
    echo "%date% %time%" > "%INSTALL_FLAG%"
    echo Installation complete.
) else (
    echo Packages already installed. Skipping.
)

echo Running %SCRIPT%...
python "%SCRIPT%"

pause
