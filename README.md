# MP4 to Text

A desktop application for **Windows and Linux** that extracts speech from a video file (`.mp4` and other formats) and **transcribes it to text**, with optional recognition of different speakers (*speaker diarization*). All processing happens **locally**: no audio or video is sent to external services.

## Features

- Graphical interface (Tkinter) and command-line mode (CLI).
- Transcription with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (OpenAI Whisper models on CTranslate2).
- Audio is decoded directly from the video via PyAV: **FFmpeg is not required**.
- Speaker recognition with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (pyannote 3.0 segmentation + WeSpeaker ResNet34 embeddings).
- Selectable model, language and device (CPU / CUDA GPU, with automatic fallback to CPU).
- VAD filter to skip silences.
- Progress bar, estimated remaining time, and cancellation at any moment.
- Rename recognized speakers (e.g. "Person 1" → "Mario").
- Export to `.txt` and `.srt`, or copy to the clipboard.
- Can be built with PyInstaller into a single executable (`.exe` on Windows, native binary on Linux).

## Supported formats

Input: `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.m4a`, `.mp3`, `.wav` (any file with an audio track readable by PyAV).
Output: `.txt` (with or without timestamps) and `.srt` (subtitles).

## Requirements

- Windows or Linux (the Linux build has been tested on Ubuntu 26.04, x86_64).
- Python 3.10+ with Tkinter (on Windows 3.11/3.12 are recommended; on Linux 3.14 has been tested).
- Linux only: system packages for Tkinter, virtual environments and `objdump` (used by PyInstaller). On Debian/Ubuntu:

  ```bash
  sudo apt install python3-tk python3-venv binutils
  ```
- Dependencies (`requirements.txt`):

| Package | Version | Purpose |
|---|---|---|
| `faster-whisper` | >= 1.2.1 | Transcription (brings in PyAV, CTranslate2, tokenizers, onnxruntime) |
| `sherpa-onnx` | >= 2.0.2 | Speaker recognition |
| `pyinstaller` | >= 6.22 | Building the executable |

- Optional: NVIDIA GPU with CUDA/cuDNN to speed up transcription.

## Installation (development)

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python mp4_to_text.py
```

### Linux

> **Important:** on many Linux distributions, Python's graphical library (**Tkinter**) is **not installed by default**. It must be installed as a system package: it cannot be installed with `pip` inside the virtual environment. Without it the application does not start, not even in command line mode, and fails with `ModuleNotFoundError: No module named 'tkinter'`.

First install the system packages (Debian/Ubuntu):

```bash
sudo apt update
sudo apt install python3-tk python3-venv
```

Check that Tkinter is available (it prints the Tk version):

```bash
python3 -c "import tkinter; print(tkinter.TkVersion)"
```

An existing `.venv` created from the system Python sees Tkinter as soon as the package is installed: there is no need to recreate it.

Then create the virtual environment and install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python mp4_to_text.py
```

## Usage

### Graphical interface

Run `python mp4_to_text.py` (or `mp4_to_text.exe` on Windows, `./mp4_to_text` on Linux) with no arguments.

1. **Video file** – pick the file with *Browse...* or paste the path.
2. **Options**
   - *Model*: Whisper model size (see table below). Default: `small`.
   - *Language*: automatic detection or a fixed language.
   - *Device*: `auto`, `cpu`, `cuda`.
   - *Skip silences (VAD)*: enabled by default.
   - *Recognize different voices*: enables diarization; *Number of voices* = `Auto` or 2–10.
   - *Show timestamps in text*: immediately refreshes the displayed text.
3. **▶ Transcribe** starts processing; **■ Cancel** stops it.
4. When finished: **Rename voices...**, **Copy**, **Save .txt**, **Save .srt**.

The text area is editable; saving to `.txt` writes the current content of the text area.

### Command line

If at least one argument is passed, the app runs without the GUI:

```powershell
# Windows
mp4_to_text.exe video.mp4 -o transcript.txt [options]
```

```bash
# Linux
./mp4_to_text video.mp4 -o transcript.txt [options]
```

| Option | Description |
|---|---|
| `video` | Input file (required) |
| `-o`, `--output` | Output `.txt` or `.srt` file (required) |
| `--model` | `tiny`, `base`, `small` (default), `medium`, `large-v3-turbo`, `large-v3` |
| `--lang` | Language code (e.g. `it`, `en`); automatic detection if omitted |
| `--device` | `auto` (default), `cpu`, `cuda` |
| `--no-vad` | Disable the silence filter |
| `--speakers N` | Enable speaker recognition: `0` = automatic count, `N` = number of speakers (negative values are rejected) |
| `--timestamps` | Add timestamps to the `.txt` output |

The output location is checked before transcribing. Invalid arguments, including an output that cannot be written, print a message and exit with code `2`.

If the transcription fails, a `<output>.error.txt` file is written when possible and the exit code is `1`. If only writing the output fails, the transcription is saved to a new file in the home directory (or in the temporary directory) and its path is reported.

On Windows the executable has no console of its own: it writes help and errors to the terminal it was started from. The terminal does not wait for it, so the messages may appear after the prompt (use `start /wait` to wait and read the exit code).

Example:

```powershell
mp4_to_text.exe meeting.mp4 -o meeting.srt --model medium --lang it --speakers 3
```

## Whisper models

| Model | Size | Notes |
|---|---|---|
| `tiny` | ~75 MB | Very fast, low accuracy |
| `base` | ~145 MB | Fast |
| `small` | ~480 MB | Good trade-off (default) |
| `medium` | ~1.5 GB | Accurate, slow |
| `large-v3-turbo` | ~1.6 GB | Very accurate, fast |
| `large-v3` | ~3 GB | Most accurate, slowest |

Languages selectable in the GUI: Italian, English, French, German, Spanish, Portuguese, Dutch, Russian, Chinese, Japanese, Arabic (plus *Auto-detect*).

## Model download and storage

Models are downloaded **on first use** (an internet connection is required) and reused afterwards:

| OS | Location |
|---|---|
| Windows | `%LOCALAPPDATA%\mp4_to_text\models\` |
| Linux | `~/mp4_to_text/models/` |

```
models/
├── (Whisper models downloaded from Hugging Face)
└── diarization/
    ├── pyannote-segmentation-3.0.onnx
    └── wespeaker_en_voxceleb_resnet34_LM.onnx
```

The diarization models come from the `k2-fsa/sherpa-onnx` releases on GitHub.

## How it works

1. **Whisper model loading** (`float16` on CUDA, `int8` on CPU; if CUDA fails, it falls back to CPU).
2. **Audio extraction** with PyAV → `float32` array, mono, 16 kHz.
3. **Diarization** (if enabled): sherpa-onnx produces speaker turns; speakers are numbered in order of appearance. With an automatic speaker count, the clustering threshold `CLUSTER_THRESHOLD = 0.5` is used (lower = more distinct speakers).
4. **Transcription** (beam size 5, optional VAD). With diarization enabled, word-level timestamps are used to split each Whisper segment into speaker-homogeneous pieces.
5. Segments are streamed to the GUI through a `queue.Queue`; transcription runs in a separate thread (`Transcriber`) and can be cancelled.

### Output format

- **Without speakers**: one line per segment; with timestamps `[hh:mm:ss - hh:mm:ss] text`.
- **With speakers**: one paragraph per turn, `Person 1: text...` (with `[hh:mm:ss]` if timestamps are on); consecutive segments from the same speaker are merged.
- **SRT**: numbered blocks with `hh:mm:ss,mmm` times, prefixed with the speaker name when present.

## Project structure

```
mp4-to-text/
├── mp4_to_text.py      # Whole application (GUI, CLI, transcription, diarization)
├── requirements.txt    # Python dependencies
├── build_exe.bat       # Windows build script
├── build_linux.sh      # Linux build script
├── mp4_to_text.spec    # PyInstaller spec generated by the Windows build
├── LICENSE             # MIT license
└── .venv/              # Virtual environment (do not commit)
```

Main components of `mp4_to_text.py`:

| Element | Role |
|---|---|
| `extract_audio` | Decodes audio from the video |
| `ensure_diarization_models` / `_download` | Downloads the diarization models |
| `diarize`, `SpeakerLookup`, `split_by_speaker` | Speaker recognition and assignment |
| `Transcriber` (thread) | Background transcription pipeline |
| `App`, `RenameDialog` | Tkinter interface |
| `render_plain`, `render_srt`, `fmt_ts` | Output formatting |
| `run_cli`, `main` | CLI mode / entry point |

## Building the executable

PyInstaller does not cross-compile: build each executable on its own operating system. Both scripts require an existing `.venv`.

### Windows

```powershell
build_exe.bat
```

The script uses `.venv`, upgrades the dependencies, cleans previous builds and runs PyInstaller (`--onefile --windowed`), bundling the data/binaries of `faster_whisper`, `ctranslate2`, `onnxruntime`, `av`, `tokenizers` and `sherpa_onnx`. Result: `dist\mp4_to_text.exe`.

### Linux

```bash
./build_linux.sh
./dist/mp4_to_text
```

The script performs the same steps with the same PyInstaller options. The generated spec is written to `build/`, so the tracked `mp4_to_text.spec` is left untouched. Result: `dist/mp4_to_text` (about 150 MB).

The binary depends on the system C library: it runs on distributions with a glibc version equal to or newer than the one of the build machine. To support older distributions, build on the oldest one you target.

### Notes

Because the Windows executable is a *windowed* app, it has no console: `stdout`/`stderr` are redirected to `os.devnull` when missing, to avoid errors from libraries such as `tqdm` and `huggingface_hub`.

## Known limitations

- The speaker embedding model (`wespeaker_en_voxceleb`) is trained on English voices; quality on other languages may vary.
- All audio is loaded into memory: very long files need proportionally more RAM.
- The first run with a new model requires a download and extra loading time.

## License

This project is released under the MIT License (see the [LICENSE](LICENSE) file).

```
MIT License

Copyright (c) 2026 Massimo Iannuzzi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The project relies on third-party components (faster-whisper, sherpa-onnx, Whisper models, pyannote, WeSpeaker) that are subject to their own licenses.
