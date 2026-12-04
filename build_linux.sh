#!/usr/bin/env bash
# ===============================================================
#  Build the mp4_to_text Linux executable with PyInstaller using
#  the .venv virtualenv
# ===============================================================
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PY=".venv/bin/python"

error() {
    echo "[ERROR] $*" >&2
    exit 1
}

[ -x "$PY" ] || error "Virtual env not found: $PY (create it with: python3 -m venv .venv)"
"$PY" -c "import tkinter" 2>/dev/null || error "Tkinter not available (Debian/Ubuntu: sudo apt install python3-tk)"
command -v objdump >/dev/null || error "objdump not found (Debian/Ubuntu: sudo apt install binutils)"

trap 'echo; echo "[ERROR] Build failed." >&2' ERR

echo "[1/3] Installing/upgrading dependencies..."
"$PY" -m pip install --upgrade -r requirements.txt

echo "[2/3] Cleaning previous builds..."
rm -rf build
rm -f dist/mp4_to_text

echo "[3/3] Building executable..."
# --specpath keeps the generated spec in build/, so the tracked
# mp4_to_text.spec is not overwritten
"$PY" -m PyInstaller --noconfirm --clean --onefile --windowed \
    --name mp4_to_text \
    --specpath build \
    --collect-data faster_whisper \
    --collect-binaries ctranslate2 \
    --collect-all onnxruntime \
    --collect-all av \
    --collect-data tokenizers \
    --collect-all sherpa_onnx \
    mp4_to_text.py

echo
echo "Build completed: $PWD/dist/mp4_to_text"
