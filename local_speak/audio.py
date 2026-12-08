"""Microphone recording and small audio helpers."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE


class Recorder:
    """Records 16 kHz mono audio from the default microphone.

    The microphone is only open between start() and stop(), so the orange
    "mic in use" dot only shows while you're holding the keys.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        self._chunks = []

        def callback(indata, frames, time_info, status):
            with self._lock:
                self._chunks.append(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", callback=callback
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is None:
            return np.zeros(0, dtype=np.float32)
        self._stream.stop()
        self._stream.close()
        self._stream = None
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)


def rms_dbfs(audio: np.ndarray) -> float:
    """Loudness of a clip in dB relative to full scale (silence is very negative)."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, 1e-6))


def save_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def load_wav(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as 16 kHz mono float32 (converting with ffmpeg if needed)."""
    import soundfile as sf

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if sr == sample_rate:
            return audio.mean(axis=1).astype(np.float32)
    except Exception:
        pass
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
         "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def play_sound(name: str) -> None:
    """Play a built-in macOS sound (Tink, Pop, Basso...) without waiting."""
    path = f"/System/Library/Sounds/{name}.aiff"
    if Path(path).exists():
        subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
