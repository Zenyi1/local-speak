"""Speech-to-text models, loaded on demand and unloaded when idle.

Engine names you can pass on the command line:
  parakeet         NVIDIA Parakeet TDT 0.6B v3 (default; English + Spanish + 23 more)
  whisper-turbo    Whisper large-v3-turbo      (needs the `whisper` extra)
  whisper-large    Whisper large-v3            (needs the `whisper` extra)
  whisper-small    Whisper small               (needs the `whisper` extra)
  parakeet:<repo or folder>   any Parakeet model in MLX format
  whisper:<repo or folder>    any Whisper model in MLX format (e.g. your fine-tune)
"""

from __future__ import annotations

import gc
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE

PRESETS = {
    "parakeet": ("parakeet", "mlx-community/parakeet-tdt-0.6b-v3"),
    "whisper-turbo": ("whisper", "mlx-community/whisper-large-v3-turbo"),
    "whisper-large": ("whisper", "mlx-community/whisper-large-v3-mlx"),
    "whisper-small": ("whisper", "mlx-community/whisper-small-mlx"),
}


def _free_mlx_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        clear = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
        clear()
    except Exception:
        pass


def mlx_peak_memory_bytes() -> int | None:
    try:
        import mlx.core as mx

        get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return int(get())
    except Exception:
        return None


def mlx_reset_peak_memory() -> None:
    try:
        import mlx.core as mx

        reset = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
        reset()
    except Exception:
        pass


def local_model_dir(repo: str, required: tuple[str, ...] = ()) -> str:
    """Folder holding the model on this Mac, downloading it only the first time.

    After the first download nothing contacts Hugging Face: no update check,
    no network delay on reload, and it works offline. Released models don't
    change; newer versions get a new name, which you pick deliberately.
    """
    local = Path(repo).expanduser()
    if local.is_dir():
        return str(local)
    from huggingface_hub import snapshot_download

    patterns = list(required) or None
    try:
        folder = snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
        if all((Path(folder) / name).exists() for name in required):
            return folder
    except Exception:  # not downloaded yet
        pass
    print(f"  downloading {repo} (first time only)…", flush=True)
    return snapshot_download(repo, allow_patterns=patterns)


class Engine:
    name: str

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def transcribe(self, audio: np.ndarray) -> str: ...


class ParakeetEngine(Engine):
    # Above this length, split the audio into overlapping chunks to bound memory.
    CHUNK_SECONDS = 120.0

    def __init__(self, repo: str) -> None:
        self.name = f"parakeet:{repo}"
        self.repo = repo
        self.model = None

    def load(self) -> None:
        if self.model is None:
            from parakeet_mlx import from_pretrained

            folder = local_model_dir(self.repo, ("config.json", "model.safetensors"))
            self.model = from_pretrained(folder)

    def unload(self) -> None:
        self.model = None
        _free_mlx_memory()

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()
        if len(audio) / SAMPLE_RATE > self.CHUNK_SECONDS:
            from .audio import save_wav

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "long.wav"
                save_wav(path, audio)
                result = self.model.transcribe(
                    path, chunk_duration=self.CHUNK_SECONDS, overlap_duration=15.0
                )
            return result.text.strip()

        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        mel = get_logmel(mx.array(audio.astype(np.float32)), self.model.preprocessor_config)
        return self.model.generate(mel)[0].text.strip()


class WhisperEngine(Engine):
    def __init__(self, repo: str, language: str | None = None, prompt: str | None = None) -> None:
        self.name = f"whisper:{repo}"
        self.repo = repo
        self.path: str | None = None  # local folder, resolved on first load
        self.language = language  # None = detect automatically (English or Spanish)
        self.prompt = prompt      # names/jargon to bias towards

    def _import(self):
        try:
            import mlx_whisper
        except ImportError as e:
            raise RuntimeError(
                "Whisper models need the optional extra: run `uv sync --extra whisper`."
            ) from e
        return mlx_whisper

    def load(self) -> None:
        self._import()
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        self.path = self.path or local_model_dir(self.repo)
        ModelHolder.get_model(self.path, mx.float16)

    def unload(self) -> None:
        try:
            from mlx_whisper.transcribe import ModelHolder

            ModelHolder.model = None
            ModelHolder.model_path = None
        except ImportError:
            pass
        _free_mlx_memory()

    def transcribe(self, audio: np.ndarray) -> str:
        mlx_whisper = self._import()
        self.path = self.path or local_model_dir(self.repo)
        result = mlx_whisper.transcribe(
            audio.astype(np.float32),
            path_or_hf_repo=self.path,
            language=self.language,
            initial_prompt=self.prompt,
            condition_on_previous_text=False,  # fewer runaway repetitions
            verbose=None,
        )
        return result["text"].strip()


def make_engine(spec: str, language: str | None = None, prompt: str | None = None) -> Engine:
    if spec in PRESETS:
        kind, repo = PRESETS[spec]
    elif ":" in spec:
        kind, repo = spec.split(":", 1)
    else:
        raise ValueError(f"Unknown engine {spec!r}. Choose from {', '.join(PRESETS)}.")
    if kind == "parakeet":
        return ParakeetEngine(repo)
    if kind == "whisper":
        return WhisperEngine(repo, language=language, prompt=prompt)
    raise ValueError(f"Unknown engine kind {kind!r} (use parakeet: or whisper:).")


class ManagedEngine:
    """Loads the model on first use and unloads it after `idle_seconds` unused.

    That keeps memory free while you're not dictating, at the cost of a short
    delay (a second or two) on the first use after a break. idle_seconds=0
    keeps the model loaded permanently.

    MLX ties its work queues ("streams") to the thread that created them, so
    a model loaded on one thread can't run on another. All model work (load,
    transcribe, unload) therefore runs on one dedicated thread.
    """

    def __init__(self, engine: Engine, idle_seconds: float = 300) -> None:
        self.engine = engine
        self.idle_seconds = idle_seconds
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
        self._loaded = False
        self._last_used = time.monotonic()
        if idle_seconds > 0:
            threading.Thread(target=self._watch_idle, daemon=True).start()

    def preload(self) -> None:
        """Start loading in the background (called as soon as you start talking)."""
        self._worker.submit(self._ensure_loaded)

    def transcribe(self, audio: np.ndarray) -> str:
        return self._worker.submit(self._transcribe, audio).result()

    # Everything below runs on the model thread only.

    def _ensure_loaded(self) -> None:
        self._last_used = time.monotonic()
        if not self._loaded:
            t0 = time.monotonic()
            self.engine.load()
            self._loaded = True
            print(f"  model loaded in {time.monotonic() - t0:.1f}s", flush=True)

    def _transcribe(self, audio: np.ndarray) -> str:
        self._ensure_loaded()
        try:
            return self.engine.transcribe(audio)
        finally:
            self._last_used = time.monotonic()

    def _unload_if_idle(self) -> None:
        if self._loaded and time.monotonic() - self._last_used > self.idle_seconds:
            self.engine.unload()
            self._loaded = False
            print("  model unloaded (idle)", flush=True)

    def _watch_idle(self) -> None:
        while True:
            time.sleep(15)
            self._worker.submit(self._unload_if_idle)
