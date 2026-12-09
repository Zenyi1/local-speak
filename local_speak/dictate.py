"""Push-to-talk dictation: hold Option+Command, speak, release. The text is
pasted wherever your cursor is."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import SAMPLE_RATE
from .audio import Recorder, play_sound, rms_dbfs
from .dataset import Dataset
from .engines import ManagedEngine, make_engine
from .hotkey import Action, run_event_tap


def check_permissions(request: bool = True) -> bool:
    """Check (and ask macOS for) the two keyboard permissions. Returns True if both are granted."""
    import Quartz

    ok = True
    listen = getattr(Quartz, "CGPreflightListenEventAccess", None)
    if listen is not None and not listen():
        ok = False
        print("✗ Input Monitoring is off: needed to notice Option+Command.")
        if request:
            Quartz.CGRequestListenEventAccess()
    post = getattr(Quartz, "CGPreflightPostEventAccess", None)
    if post is not None and not post():
        ok = False
        print("✗ Accessibility is off: needed to paste the text.")
        if request:
            Quartz.CGRequestPostEventAccess()
    if not ok:
        print(
            "\nOpen System Settings > Privacy & Security, turn on Input Monitoring\n"
            "and Accessibility for your terminal app (Terminal, iTerm, ...),\n"
            "then quit the terminal completely (Cmd+Q), reopen it and run this again."
        )
    return ok


class Controller:
    """Turns hotkey actions into recordings.

    If one of the two keys slips during a dictation, recording carries on
    and waits up to `grace` seconds for it to come back. Releasing both keys
    still ends the recording immediately, so a normal release adds no delay.
    `not_recording` is cleared while you're recording, so pasting can wait
    for you instead of landing in the middle of your next dictation.
    """

    def __init__(
        self,
        recorder,
        on_audio: Callable[[np.ndarray], None],
        on_start: Callable[[], None] = lambda: None,
        min_seconds: float = 0.4,
        grace: float = 0.5,
        log: Callable[[str], None] = lambda msg: print(msg, flush=True),
    ) -> None:
        self.recorder = recorder
        self.on_audio = on_audio
        self.on_start = on_start
        self.min_seconds = min_seconds
        self.grace = grace
        self.log = log
        self.not_recording = threading.Event()
        self.not_recording.set()
        self._started = 0.0

    @property
    def active(self) -> bool:
        return not self.not_recording.is_set()

    def run(self, actions: "queue.Queue[Action]") -> None:
        while True:
            self.handle(actions.get(), actions)

    def handle(self, action: Action, actions: "queue.Queue[Action]") -> None:
        try:
            if action is Action.START and not self.active:
                self.not_recording.clear()
                self.recorder.start()
                self._started = time.monotonic()
                self.on_start()
            elif action is Action.PARTIAL and self.active:
                self._wait_for_key_to_return(actions)
            elif action is Action.STOP and self.active:
                self._finish()
            elif action is Action.CANCEL and self.active:
                self.recorder.stop()
                self.not_recording.set()
                self.log("  (cancelled: another shortcut was pressed)")
            # RESUME/STOP after a recording already ended: nothing to do.
        except Exception:
            self.recorder.stop()
            self.not_recording.set()
            raise

    def _wait_for_key_to_return(self, actions: "queue.Queue[Action]") -> None:
        # Blocks on the queue (no polling) until the next key event or timeout.
        try:
            nxt = actions.get(timeout=self.grace)
        except queue.Empty:
            self._finish()  # one key still held, the other gone: you're done
            return
        if nxt is Action.RESUME:
            self.log("  (a key slipped; still listening)")
            return
        self.handle(nxt, actions)

    def _finish(self) -> None:
        audio = self.recorder.stop()
        held = time.monotonic() - self._started
        self.not_recording.set()
        if held < self.min_seconds:
            self.log("  (too short, ignored)")
            return
        self.on_audio(audio)


def run(
    engine_spec: str = "parakeet",
    idle_unload_seconds: float = 300,
    save_clips: bool = True,
    data_dir: Path | None = None,
    language: str | None = None,
    prompt: str | None = None,
    min_seconds: float = 0.4,
    silence_dbfs: float = -60.0,
    restore_clipboard: bool = True,
    sounds: bool = True,
) -> None:
    from .paste import paste_text

    if not check_permissions():
        return

    engine = ManagedEngine(make_engine(engine_spec, language, prompt), idle_unload_seconds)
    recorder = Recorder()
    dataset = (Dataset(data_dir) if data_dir else Dataset()) if save_clips else None
    actions: queue.Queue[Action] = queue.Queue()
    jobs: queue.Queue[np.ndarray] = queue.Queue()

    def sound(name: str) -> None:
        if sounds:
            play_sound(name)

    def on_start() -> None:
        sound("Tink")
        engine.preload()
        print("● listening…", flush=True)

    def on_audio(audio: np.ndarray) -> None:
        sound("Pop")
        jobs.put(audio)

    controller = Controller(recorder, on_audio, on_start, min_seconds=min_seconds)

    def control_loop() -> None:
        while True:
            try:
                controller.run(actions)
            except Exception as e:  # keep running whatever happens
                sound("Basso")
                print(f"  ! recording error: {e}", flush=True)

    def transcribe_loop() -> None:
        while True:
            audio = jobs.get()
            try:
                if audio.size and not np.any(audio):
                    print(
                        "  ! the microphone gave pure silence: check that your terminal has\n"
                        "    the Microphone permission (System Settings > Privacy & Security).",
                        flush=True,
                    )
                    continue
                if rms_dbfs(audio) < silence_dbfs:
                    print("  (nothing heard, ignored)", flush=True)
                    continue
                t0 = time.monotonic()
                text = engine.transcribe(audio)
                took = time.monotonic() - t0
                seconds = len(audio) / SAMPLE_RATE
                print(f"  [{seconds:.1f}s audio → {took:.2f}s] {text or '(no words)'}", flush=True)
                if text:
                    paste_text(
                        text + " ",
                        restore_clipboard=restore_clipboard,
                        not_recording=controller.not_recording,
                    )
                if dataset is not None:
                    dataset.add(audio, text, engine.engine.name, SAMPLE_RATE)
            except Exception as e:
                sound("Basso")
                print(f"  ! transcription error: {e}", flush=True)

    threading.Thread(target=control_loop, daemon=True).start()
    threading.Thread(target=transcribe_loop, daemon=True).start()

    print(f"local-speak ready · model: {engine.engine.name}")
    print("Hold Option+Command and speak; release to paste. Ctrl+C here to quit.")
    if dataset is not None:
        print(f"Saving clips for review/training to {dataset.root} (turn off with --no-save).")
    if idle_unload_seconds > 0:
        print(f"The model unloads after {idle_unload_seconds:.0f}s idle and reloads when you talk.")
    print("Loading the model now (the very first run downloads it, ~1-2 GB)…", flush=True)
    engine.preload()
    try:
        run_event_tap(actions.put)
    except KeyboardInterrupt:
        recorder.stop()
        print("\nbye")


def check(seconds: float = 3.0) -> None:
    """Test permissions and the microphone without the hotkey."""
    perms = check_permissions()
    print(f"Recording {seconds:.0f}s from your microphone: say something…", flush=True)
    recorder = Recorder()
    recorder.start()
    time.sleep(seconds)
    audio = recorder.stop()
    level = rms_dbfs(audio)
    if audio.size and not np.any(audio):
        print("✗ Microphone: pure silence. Give your terminal the Microphone permission.")
    elif level < -60:
        print(f"? Microphone: very quiet ({level:.0f} dBFS). Is the right input selected?")
    else:
        print(f"✓ Microphone works ({level:.0f} dBFS).")
    if perms:
        print("✓ Input Monitoring and Accessibility are on.")
