@echo off
REM ===============================================================
REM  Build mp4_to_text.exe with PyInstaller using the .venv virtualenv
REM ===============================================================
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Virtual env not found: %PY%
    exit /b 1
)

echo [1/3] Installing/upgrading dependencies...
"%PY%" -m pip install --upgrade -r requirements.txt
if errorlevel 1 goto :error

echo [2/3] Cleaning previous builds...
if exist build rmdir /s /q build
if exist dist\mp4_to_text.exe del /q dist\mp4_to_text.exe

echo [3/3] Building executable...
"%PY%" -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name mp4_to_text ^
    --collect-data faster_whisper ^
    --collect-binaries ctranslate2 ^
    --collect-all onnxruntime ^
    --collect-all av ^
    --collect-data tokenizers ^
    --collect-all sherpa_onnx ^
    mp4_to_text.py
if errorlevel 1 goto :error

echo.
echo Build completed: %CD%\dist\mp4_to_text.exe
exit /b 0

:error
echo.
echo [ERROR] Build failed.
exit /b 1
