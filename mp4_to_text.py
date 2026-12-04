"""
mp4_to_text - Extracts speech from an .mp4 video file and transcribes it to text.

Uses faster-whisper (OpenAI Whisper models on CTranslate2) for transcription
and PyAV (bundled with faster-whisper) to decode the audio directly from the
video file, so FFmpeg does not need to be installed separately.

Optionally recognizes different voices (speaker diarization) with sherpa-onnx
(pyannote segmentation 3.0 + WeSpeaker ResNet34 models) and splits the text
by person.
"""

from __future__ import annotations

import bisect
import contextlib
import multiprocessing
import os
import queue
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# In a "windowed" .exe stdout/stderr are None: some libraries (tqdm,
# huggingface_hub) write to them and would fail.
MISSING_STREAMS = [n for n in ("stdout", "stderr") if getattr(sys, n) is None]
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

APP_NAME = "mp4_to_text"
APP_TITLE = "MP4 to Text - Speech transcription"

MODELS = {
    "tiny": "tiny (~75 MB, very fast, low accuracy)",
    "base": "base (~145 MB, fast)",
    "small": "small (~480 MB, good trade-off)",
    "medium": "medium (~1.5 GB, accurate, slow)",
    "large-v3-turbo": "large-v3-turbo (~1.6 GB, very accurate, fast)",
    "large-v3": "large-v3 (~3 GB, most accurate, slowest)",
}

AUTO_LANGUAGE = "Auto-detect"
LANGUAGES = {
    AUTO_LANGUAGE: None,
    "Italian": "it",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Portuguese": "pt",
    "Dutch": "nl",
    "Russian": "ru",
    "Chinese": "zh",
    "Japanese": "ja",
    "Arabic": "ar",
}

SPEAKER_COUNTS = ["Auto"] + [str(n) for n in range(2, 11)]

VIDEO_TYPES = [
    ("MP4 video", "*.mp4"),
    ("Other video/audio", "*.mkv *.mov *.avi *.webm *.m4a *.mp3 *.wav"),
    ("All files", "*.*"),
]

SAMPLE_RATE = 16000

_GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_URL = f"{_GH}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = f"{_GH}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
# Clustering threshold when the number of voices is automatic:
# lower = more distinct voices, higher = voices merged together.
CLUSTER_THRESHOLD = 0.5


# --------------------------------------------------------------------- utils
def models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    path = Path(base) / APP_NAME / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fmt_ts(seconds: float, srt: bool = False) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    if srt:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def speaker_label(spk: int, names: dict[int, str]) -> str:
    return names.get(spk) or f"Person {spk + 1}"


def render_plain(segments, names: dict[int, str], timestamps: bool) -> str:
    """Final text: one line per segment, or one paragraph per speaker turn."""
    out: list[str] = []
    last_spk = None
    for start, end, text, spk in segments:
        if spk is None:
            ts = f"[{fmt_ts(start)} - {fmt_ts(end)}] " if timestamps else ""
            out.append(f"{ts}{text}\n")
        elif spk == last_spk and out:
            out[-1] = out[-1][:-2] + " " + text + "\n\n"
        else:
            ts = f"[{fmt_ts(start)}] " if timestamps else ""
            out.append(f"{ts}{speaker_label(spk, names)}: {text}\n\n")
        last_spk = spk
    return "".join(out)


def render_srt(segments, names: dict[int, str]) -> str:
    blocks = []
    for i, (s, e, t, spk) in enumerate(segments, 1):
        if spk is not None:
            t = f"{speaker_label(spk, names)}: {t}"
        blocks.append(f"{i}\n{fmt_ts(s, True)} --> {fmt_ts(e, True)}\n{t}\n")
    return "\n".join(blocks)


def cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class TranscriptionCancelled(Exception):
    pass


def extract_audio(path: str, cancel: threading.Event | None = None,
                  on_progress=None):
    """Decode the video's audio track into a mono 16 kHz float32 array."""
    import av
    import numpy as np

    chunks = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    with av.open(path, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("The file does not contain an audio track.")
        stream = container.streams.audio[0]
        total = float(stream.duration * stream.time_base) if stream.duration else (
            container.duration / 1_000_000 if container.duration else 0.0)
        for frame in container.decode(stream):
            if cancel is not None and cancel.is_set():
                raise TranscriptionCancelled
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
            if on_progress and total > 0 and frame.time is not None:
                on_progress(min(100.0, frame.time / total * 100))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("No audio could be decoded from the file.")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


# ---------------------------------------------------------- diarization
@contextlib.contextmanager
def _atomic_path(dest: Path):
    """Yield a temporary '.part' path that becomes `dest` only if the block
    succeeds, so that a partial file is never mistaken for a complete one."""
    tmp = dest.with_name(dest.name + ".part")
    try:
        yield tmp
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _download(url: str, dest: Path, cancel: threading.Event, on_progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": APP_NAME})
    with _atomic_path(dest) as tmp:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancel.is_set():
                    raise TranscriptionCancelled
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if on_progress and total:
                    on_progress(done / total * 100)
        # read() returns b"" without raising if the connection drops early
        if total and done != total:
            raise RuntimeError(f"Incomplete download: received {done} of {total} bytes. "
                               "Check the connection and try again.")


def ensure_diarization_models(cancel: threading.Event, post) -> tuple[Path, Path]:
    """Download (first time only) the models used for voice recognition."""
    d = models_dir() / "diarization"
    d.mkdir(parents=True, exist_ok=True)
    seg = d / "pyannote-segmentation-3.0.onnx"
    emb = d / "wespeaker_en_voxceleb_resnet34_LM.onnx"

    if not seg.exists():
        archive = d / "segmentation.tar.bz2"
        _download(SEGMENTATION_URL, archive, cancel,
                  lambda p: post("progress_raw", p, f"Downloading voice segmentation model: {p:.0f}%"))
        with tarfile.open(archive, "r:bz2") as tar:
            member = next((m for m in tar.getmembers()
                           if m.isfile() and m.name.endswith("/model.onnx")), None)
            if member is None:
                raise RuntimeError("Invalid segmentation model archive.")
            with _atomic_path(seg) as tmp:
                with tar.extractfile(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        archive.unlink(missing_ok=True)

    if not emb.exists():
        _download(EMBEDDING_URL, emb, cancel,
                  lambda p: post("progress_raw", p, f"Downloading voice recognition model: {p:.0f}%"))
    return seg, emb


def diarize(audio, num_speakers: int, seg_model: Path, emb_model: Path,
            cancel: threading.Event, on_progress=None) -> list[tuple[float, float, int]]:
    """Return the speaking turns [(start, end, speaker)], with speakers numbered
    0, 1, 2... in order of appearance."""
    import sherpa_onnx

    threads = max(1, os.cpu_count() or 4)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model)),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers > 0 else -1,
            threshold=CLUSTER_THRESHOLD),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Invalid voice recognition configuration.")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    def callback(done: int, total: int) -> int:
        if on_progress and total:
            on_progress(done / total * 100)
        return 1 if cancel.is_set() else 0

    result = sd.process(audio, callback=callback)
    if cancel.is_set():
        raise TranscriptionCancelled
    raw = [(r.start, r.end, r.speaker) for r in result.sort_by_start_time()]

    remap: dict[int, int] = {}
    turns = []
    for start, end, spk in raw:
        remap.setdefault(spk, len(remap))
        turns.append((start, end, remap[spk]))
    return turns


class SpeakerLookup:
    """Find which voice is speaking in a given time interval."""

    def __init__(self, turns: list[tuple[float, float, int]]):
        self.turns = turns
        self.starts = [t[0] for t in turns]

    def at(self, t0: float, t1: float) -> int | None:
        if not self.turns:
            return None
        i = bisect.bisect_right(self.starts, t1)
        lo, hi = max(0, i - 8), min(len(self.turns), i + 1)
        best, best_ov = None, 0.0
        nearest, nearest_d = None, float("inf")
        for s, e, spk in self.turns[lo:hi]:
            ov = min(e, t1) - max(s, t0)
            if ov > best_ov:
                best, best_ov = spk, ov
            d = max(s - t1, t0 - e, 0.0)
            if d < nearest_d:
                nearest, nearest_d = spk, d
        return best if best is not None else nearest


def split_by_speaker(seg, lookup: SpeakerLookup):
    """Split a Whisper segment into pieces with a single voice each, using the
    timings of the individual words."""
    words = [w for w in (seg.words or []) if w.word.strip()]
    if not words:
        return [(seg.start, seg.end, seg.text.strip(), lookup.at(seg.start, seg.end))]
    runs: list[list] = []
    for w in words:
        spk = lookup.at(w.start, w.end)
        if runs and runs[-1][0] == spk:
            runs[-1][1].append(w)
        else:
            runs.append([spk, [w]])
    return [(ws[0].start, ws[-1].end, "".join(w.word for w in ws).strip(), spk)
            for spk, ws in runs]


# -------------------------------------------------------------- worker
class Transcriber(threading.Thread):
    """Runs the transcription in the background and talks to the GUI via a queue."""

    def __init__(self, video: str, model: str, language: str | None,
                 device: str, vad: bool, out_q: queue.Queue,
                 diarization: bool = False, num_speakers: int = 0):
        super().__init__(daemon=True)
        self.video = video
        self.model = model
        self.language = language
        self.device = device
        self.vad = vad
        self.diarization = diarization
        self.num_speakers = num_speakers
        self.q = out_q
        self.cancel_event = threading.Event()

    def post(self, kind: str, *payload):
        self.q.put((kind, *payload))

    def check_cancel(self):
        if self.cancel_event.is_set():
            raise TranscriptionCancelled

    def run(self):
        try:
            self._run()
        except TranscriptionCancelled:
            self.post("cancelled")
        except Exception as exc:  # noqa: BLE001
            self.post("error", f"{type(exc).__name__}: {exc}")

    def _load_model(self):
        from faster_whisper import WhisperModel

        self.post("status", f"Loading model '{self.model}' "
                            "(downloaded on first use, please wait)...")
        self.post("indeterminate", True)

        device = self.device
        if device == "auto":
            device = "cuda" if cuda_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        try:
            return WhisperModel(self.model, device=device, compute_type=compute_type,
                                download_root=str(models_dir()),
                                cpu_threads=max(1, (os.cpu_count() or 4)))
        except Exception:
            if device == "cuda":
                # Fall back to CPU if CUDA/cuDNN are not available
                self.post("status", "GPU not usable, falling back to CPU...")
                return WhisperModel(self.model, device="cpu", compute_type="int8",
                                    download_root=str(models_dir()))
            raise

    def _throttled(self, label: str):
        last = [-1.0]

        def report(pct: float):
            if pct - last[0] >= 1 or pct >= 100:
                last[0] = pct
                self.post("progress_raw", pct, f"{label}: {pct:.0f}%")
        return report

    def _run(self):
        model = self._load_model()
        self.check_cancel()

        self.post("indeterminate", False)
        self.post("status", "Extracting audio from video...")
        audio = extract_audio(self.video, self.cancel_event,
                              self._throttled("Audio extraction"))

        lookup = None
        if self.diarization:
            self.post("status", "Preparing voice recognition...")
            seg_model, emb_model = ensure_diarization_models(self.cancel_event, self.post)
            self.check_cancel()
            self.post("progress_raw", 0, "Voice recognition in progress...")
            turns = diarize(audio, self.num_speakers, seg_model, emb_model,
                            self.cancel_event, self._throttled("Voice recognition"))
            n = len({t[2] for t in turns})
            self.post("speakers", n)
            lookup = SpeakerLookup(turns)

        self.post("status", "Detecting language...")
        self.post("indeterminate", True)
        segments, info = model.transcribe(
            audio,
            language=self.language,
            vad_filter=self.vad,
            beam_size=5,
            word_timestamps=lookup is not None,
        )
        duration = info.duration or 0.0
        self.post("indeterminate", False)
        self.post("info", info.language, info.language_probability, duration)

        start = time.time()
        for seg in segments:  # generator: transcription actually happens here
            self.check_cancel()
            if lookup is None:
                self.post("segment", seg.start, seg.end, seg.text.strip(), None)
            else:
                for piece in split_by_speaker(seg, lookup):
                    if piece[2]:
                        self.post("segment", *piece)
            if duration > 0:
                pct = min(100.0, seg.end / duration * 100)
                elapsed = time.time() - start
                eta = elapsed / pct * (100 - pct) if pct > 0 else 0
                self.post("progress", pct, eta)
        self.post("done", time.time() - start)


# ------------------------------------------------------------------ GUI
class RenameDialog(tk.Toplevel):
    def __init__(self, parent: "App", speakers: list[int]):
        super().__init__(parent)
        self.title("Rename voices")
        self.transient(parent)
        self.resizable(False, False)
        self.parent = parent
        self.entries: dict[int, tk.StringVar] = {}
        frm = ttk.Frame(self, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Assign a name to each recognized voice:").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        for r, spk in enumerate(speakers, 1):
            ttk.Label(frm, text=f"Person {spk + 1}:").grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=parent.speaker_names.get(spk, ""))
            ttk.Entry(frm, textvariable=var, width=30).grid(row=r, column=1, pady=2, padx=(8, 0))
            self.entries[spk] = var
        btns = ttk.Frame(frm)
        btns.grid(row=len(speakers) + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="OK", command=self.apply).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left")
        self.bind("<Return>", lambda e: self.apply())
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()

    def apply(self):
        for spk, var in self.entries.items():
            name = var.get().strip()
            if name:
                self.parent.speaker_names[spk] = name
            else:
                self.parent.speaker_names.pop(spk, None)
        self.parent.refresh_text()
        self.destroy()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("920x680")
        self.minsize(720, 500)

        self.q: queue.Queue = queue.Queue()
        self.worker: Transcriber | None = None
        self.segments: list[tuple[float, float, str, int | None]] = []
        self.speaker_names: dict[int, str] = {}
        self._last_spk = None

        self.var_file = tk.StringVar()
        self.var_model = tk.StringVar(value=MODELS["small"])
        self.var_lang = tk.StringVar(value=AUTO_LANGUAGE)
        self.var_device = tk.StringVar(value="auto")
        self.var_vad = tk.BooleanVar(value=True)
        self.var_ts = tk.BooleanVar(value=False)
        self.var_diar = tk.BooleanVar(value=False)
        self.var_nspk = tk.StringVar(value=SPEAKER_COUNTS[0])
        self.var_status = tk.StringVar(value="Select a video file to begin.")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll_queue)

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        top = ttk.LabelFrame(self, text="Video file")
        top.pack(fill="x", **pad)
        ttk.Entry(top, textvariable=self.var_file).pack(
            side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(top, text="Browse...", command=self.browse).pack(
            side="left", padx=6, pady=6)

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", **pad)

        ttk.Label(opts, text="Model:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Combobox(opts, textvariable=self.var_model, values=list(MODELS.values()),
                     state="readonly", width=48).grid(row=0, column=1, sticky="w", pady=4)

        ttk.Label(opts, text="Language:").grid(row=0, column=2, sticky="w", padx=(16, 6))
        ttk.Combobox(opts, textvariable=self.var_lang, values=list(LANGUAGES),
                     state="readonly", width=22).grid(row=0, column=3, sticky="w")

        ttk.Label(opts, text="Device:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Combobox(opts, textvariable=self.var_device, values=["auto", "cpu", "cuda"],
                     state="readonly", width=10).grid(row=1, column=1, sticky="w", pady=4)

        ttk.Checkbutton(opts, text="Skip silences (VAD)", variable=self.var_vad).grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(16, 6))

        diar = ttk.Frame(opts)
        diar.grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 6))
        ttk.Checkbutton(diar, text="Recognize different voices", variable=self.var_diar,
                        command=self._toggle_diar).pack(side="left")
        ttk.Label(diar, text="  Number of voices:").pack(side="left")
        self.cmb_nspk = ttk.Combobox(diar, textvariable=self.var_nspk, values=SPEAKER_COUNTS,
                                     state="disabled", width=11)
        self.cmb_nspk.pack(side="left", padx=4)

        ttk.Checkbutton(opts, text="Show timestamps in text", variable=self.var_ts,
                        command=self.refresh_text).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=(16, 6), pady=(0, 6))

        actions = ttk.Frame(self)
        actions.pack(fill="x", **pad)
        self.btn_start = ttk.Button(actions, text="▶ Transcribe", command=self.start)
        self.btn_start.pack(side="left")
        self.btn_cancel = ttk.Button(actions, text="■ Cancel", command=self.cancel,
                                     state="disabled")
        self.btn_cancel.pack(side="left", padx=6)
        self.btn_srt = ttk.Button(actions, text="Save .srt", command=self.save_srt,
                                  state="disabled")
        self.btn_srt.pack(side="right")
        self.btn_txt = ttk.Button(actions, text="Save .txt", command=self.save_txt,
                                  state="disabled")
        self.btn_txt.pack(side="right", padx=6)
        self.btn_copy = ttk.Button(actions, text="Copy", command=self.copy_text,
                                   state="disabled")
        self.btn_copy.pack(side="right")
        self.btn_rename = ttk.Button(actions, text="Rename voices...",
                                     command=self.rename_speakers, state="disabled")
        self.btn_rename.pack(side="right", padx=6)

        self.progress = ttk.Progressbar(self, maximum=100)
        self.progress.pack(fill="x", **pad)
        ttk.Label(self, textvariable=self.var_status, anchor="w").pack(fill="x", padx=8)

        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, **pad)
        self.text = tk.Text(frame, wrap="word", font=("Segoe UI", 11), undo=True)
        self.text.tag_configure("spk", font=("Segoe UI", 11, "bold"), foreground="#1f4e9c")
        self.text.tag_configure("ts", foreground="#777777")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ------------------------------------------------------------ actions
    def _toggle_diar(self):
        self.cmb_nspk.configure(state="readonly" if self.var_diar.get() else "disabled")

    def browse(self):
        path = filedialog.askopenfilename(title="Select a video file",
                                          filetypes=VIDEO_TYPES)
        if path:
            self.var_file.set(path)

    def selected_model(self) -> str:
        label = self.var_model.get()
        return next((k for k, v in MODELS.items() if v == label), "small")

    def speakers_present(self) -> list[int]:
        return sorted({s[3] for s in self.segments if s[3] is not None})

    def set_running(self, running: bool):
        self.btn_start.configure(state="disabled" if running else "normal")
        self.btn_cancel.configure(state="normal" if running else "disabled")
        state = "disabled" if running or not self.segments else "normal"
        for b in (self.btn_txt, self.btn_srt, self.btn_copy):
            b.configure(state=state)
        has_spk = not running and bool(self.speakers_present())
        self.btn_rename.configure(state="normal" if has_spk else "disabled")

    def start(self):
        path = self.var_file.get().strip().strip('"')
        if not path or not Path(path).is_file():
            messagebox.showwarning(APP_TITLE, "Select a valid video file.")
            return
        self.segments.clear()
        self.speaker_names.clear()
        self._last_spk = None
        self.text.delete("1.0", "end")
        self.progress.configure(mode="determinate", value=0)
        nspk = self.var_nspk.get()
        self.worker = Transcriber(path, self.selected_model(),
                                  LANGUAGES[self.var_lang.get()],
                                  self.var_device.get(), self.var_vad.get(), self.q,
                                  diarization=self.var_diar.get(),
                                  num_speakers=int(nspk) if nspk.isdigit() else 0)
        self.set_running(True)
        self.worker.start()

    def cancel(self):
        if self.worker and self.worker.is_alive():
            self.worker.cancel_event.set()
            self.var_status.set("Cancelling...")

    def append_segment(self, start: float, end: float, text: str, spk: int | None):
        ts_on = self.var_ts.get()
        if spk is None:
            if ts_on:
                self.text.insert("end", f"[{fmt_ts(start)} - {fmt_ts(end)}] ", ("ts",))
            self.text.insert("end", text + "\n")
        elif spk == self._last_spk:
            # same speaker: continue the paragraph (which ends with "\n\n")
            self.text.insert("end-3c", " " + text)
        else:
            if ts_on:
                self.text.insert("end", f"[{fmt_ts(start)}] ", ("ts",))
            self.text.insert("end", speaker_label(spk, self.speaker_names) + ":", ("spk",),
                             f" {text}\n\n")
        self._last_spk = spk

    def refresh_text(self):
        if self.worker and self.worker.is_alive():
            return
        if not self.segments:
            return
        self.text.delete("1.0", "end")
        self._last_spk = None
        for seg in self.segments:
            self.append_segment(*seg)

    def rename_speakers(self):
        spks = self.speakers_present()
        if spks:
            RenameDialog(self, spks)

    def default_out(self, ext: str) -> tuple[str, str]:
        src = Path(self.var_file.get())
        return str(src.parent), src.stem + ext

    def save_txt(self):
        d, name = self.default_out(".txt")
        path = filedialog.asksaveasfilename(initialdir=d, initialfile=name,
                                            defaultextension=".txt",
                                            filetypes=[("Text", "*.txt")])
        if path:
            self.write_output(path, self.text.get("1.0", "end-1c"))

    def save_srt(self):
        d, name = self.default_out(".srt")
        path = filedialog.asksaveasfilename(initialdir=d, initialfile=name,
                                            defaultextension=".srt",
                                            filetypes=[("SRT subtitles", "*.srt")])
        if path:
            self.write_output(path, render_srt(self.segments, self.speaker_names))

    def write_output(self, path: str, content: str):
        try:
            Path(path).write_text(content, encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            self.var_status.set("Error: file not saved.")
            messagebox.showerror(APP_TITLE, f"Could not save the file:\n{path}\n\n{exc}\n\n"
                                            "The transcription is still available: "
                                            "try another location.")
        else:
            self.var_status.set(f"Saved: {path}")

    def copy_text(self):
        self.clipboard_clear()
        self.clipboard_append(self.text.get("1.0", "end-1c"))
        self.var_status.set("Text copied to clipboard.")

    # ------------------------------------------------------- queue events
    def poll_queue(self):
        try:
            while True:
                self.handle(*self.q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self.poll_queue)

    def _reset_progress(self):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)

    def handle(self, kind, *p):
        if kind == "status":
            self.var_status.set(p[0])
        elif kind == "indeterminate":
            if p[0]:
                self.progress.configure(mode="indeterminate")
                self.progress.start(15)
            else:
                self._reset_progress()
        elif kind == "progress_raw":
            self.progress.stop()
            self.progress.configure(mode="determinate", value=p[0])
            self.var_status.set(p[1])
        elif kind == "speakers":
            self.var_status.set(f"Voices recognized: {p[0]}")
        elif kind == "info":
            lang, prob, dur = p
            self.var_status.set(f"Language: {lang} ({prob:.0%}) - duration {fmt_ts(dur)} - "
                                "transcription in progress...")
        elif kind == "segment":
            self.segments.append(p)
            self.append_segment(*p)
            self.text.see("end")
        elif kind == "progress":
            pct, eta = p
            self.progress.configure(value=pct)
            self.var_status.set(f"Transcription: {pct:.0f}% - estimated time remaining "
                                f"{fmt_ts(eta)}")
        elif kind == "done":
            self.progress.configure(mode="determinate", value=100)
            n = len(self.speakers_present())
            extra = f" - {n} voices" if n else ""
            self.var_status.set(f"Completed in {fmt_ts(p[0])} - "
                                f"{len(self.segments)} segments{extra}.")
            self.set_running(False)
        elif kind == "cancelled":
            self._reset_progress()
            self.var_status.set("Transcription cancelled.")
            self.set_running(False)
        elif kind == "error":
            self._reset_progress()
            self.var_status.set("Error during transcription.")
            self.set_running(False)
            messagebox.showerror(APP_TITLE, p[0])

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_TITLE, "Transcription in progress. Quit?"):
                return
            self.worker.cancel_event.set()
        self.destroy()


# ------------------------------------------------------------------ CLI
def attach_parent_console():
    """The Windows .exe is "windowed" and starts without a console: borrow the
    one of the calling terminal, so that help and errors can be read."""
    if os.name != "nt" or not MISSING_STREAMS:
        return
    import ctypes

    if not ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
        return  # not started from a terminal
    for name in MISSING_STREAMS:
        with contextlib.suppress(OSError):
            setattr(sys, name, open("CONOUT$", "w", encoding="utf-8", errors="replace"))


def speaker_count(value: str) -> int:
    """argparse type for --speakers: an integer >= 0."""
    import argparse

    try:
        n = int(value)
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"invalid value '{value}': use 0 (automatic) or the number of voices")
    return n


def output_problem(out: Path) -> str | None:
    """Why `out` cannot be written, or None. Checked before transcribing."""
    if out.is_dir():
        return f"the output is a directory: {out}"
    if not out.parent.is_dir():
        return f"the output directory does not exist: {out.parent}"
    try:
        if out.exists():
            with open(out, "a", encoding="utf-8"):  # does not alter the content
                pass
        else:
            with tempfile.TemporaryFile(dir=out.parent):
                pass
    except OSError as exc:
        return f"the output is not writable: {exc}"
    return None


def save_fallback(out: Path, text: str) -> Path | None:
    """Save the transcription in a new file elsewhere, when `out` fails."""
    for folder in (Path.home(), Path(tempfile.gettempdir())):
        try:
            with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=folder, prefix=f"{out.stem[:50]}_",
                    suffix=out.suffix, delete=False) as f:
                f.write(text)
            return Path(f.name)
        except OSError:
            continue
    return None


def report_error(out: Path, message: str):
    """Print the error and, if possible, write it next to the output file."""
    with contextlib.suppress(OSError):
        out.with_suffix(".error.txt").write_text(message, encoding="utf-8")
    with contextlib.suppress(OSError):
        print(message, file=sys.stderr)


def run_cli(argv: list[str]) -> int:
    """Mode without GUI:
    mp4_to_text.exe video.mp4 -o text.txt [--model small] [--lang it] [--speakers 0|N]"""
    import argparse

    attach_parent_console()
    ap = argparse.ArgumentParser(prog=APP_NAME)
    ap.add_argument("video")
    ap.add_argument("-o", "--output", required=True, help="output .txt or .srt file")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--lang", default=None, help="language code (e.g. it, en)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--speakers", type=speaker_count, default=None, metavar="N",
                    help="recognize voices: 0 = automatic count, N = number of voices")
    ap.add_argument("--timestamps", action="store_true", help="timestamps in the .txt")
    a = ap.parse_args(argv)
    out = Path(a.output)
    problem = output_problem(out)
    if problem:
        ap.error(problem)

    q: queue.Queue = queue.Queue()
    Transcriber(a.video, a.model, a.lang, a.device, not a.no_vad, q,
                diarization=a.speakers is not None,
                num_speakers=a.speakers or 0).run()
    segs, error = [], None
    while not q.empty():
        kind, *p = q.get()
        if kind == "segment":
            segs.append(tuple(p))
        elif kind == "error":
            error = p[0]
    if error:
        report_error(out, error)
        return 1
    if out.suffix.lower() == ".srt":
        text = render_srt(segs, {})
    else:
        text = render_plain(segs, {}, a.timestamps)
    try:
        out.write_text(text, encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        saved = save_fallback(out, text)
        where = (f"The transcription was saved to: {saved}" if saved
                 else f"No fallback location is writable. Transcription:\n\n{text}")
        report_error(out, f"Could not write {out}: {exc}\n{where}")
        return 1
    return 0


def main():
    # In a frozen executable, multiprocessing helpers (e.g. the resource tracker
    # on Linux) re-run the program: handle them before parsing the arguments.
    multiprocessing.freeze_support()
    if len(sys.argv) > 1:
        sys.exit(run_cli(sys.argv[1:]))
    App().mainloop()


if __name__ == "__main__":
    main()
