@echo off
:: never resolve commands from the current folder
set NoDefaultCurrentDirectoryInExePath=1
cd /d "%~dp0"

set PYTHON=
where py >nul 2>&1 && set PYTHON=py
if not defined PYTHON where python >nul 2>&1 && set PYTHON=python
if not defined PYTHON (
    echo [ERROR] Python not found.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ============================================
echo  Installing AI upscaling dependencies...
echo ============================================
%PYTHON% "%~dp0upscaler_common.py" --install
if errorlevel 1 (
    echo [ERROR] Installation failed.
) else (
    echo Done! You can now run: python upscale.py your_video.mp4 --mode ai
)
pause
