"""Go through saved clips: listen, fix the transcript, mark the language.

Corrected clips become your test set (to measure models) and training set
(to fine-tune one). Be strict: the transcript must be exactly what you said.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from .dataset import Dataset, summary

HELP = (
    "  Enter = model got it right · e = edit · p = play again · l = switch language (en/es)\n"
    "  x = reject (noise, cut off, not worth keeping) · n = skip for now · q = quit\n"
    "  Or just type the full correct sentence and press Enter."
)


def _input_prefilled(prompt: str, text: str) -> str:
    """input() with `text` already typed in, so you only fix the wrong words."""
    try:
        import readline

        readline.set_startup_hook(lambda: readline.insert_text(text))
        try:
            return input(prompt)
        finally:
            readline.set_startup_hook()
    except ImportError:
        print(f"  current: {text}")
        return input(prompt + "(empty = keep) ") or text


class _Player:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def play(self, path: Path) -> None:
        self.stop()
        self.proc = subprocess.Popen(
            ["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


def run(data_dir: Path | None = None) -> None:
    dataset = Dataset(data_dir) if data_dir else Dataset()
    todo = [c for c in dataset.load() if c.status == "draft"]
    print(summary(dataset.load()))
    if not todo:
        print("Nothing to review. Dictate some more first.")
        return
    print(HELP)
    player = _Player()
    try:
        for i, clip in enumerate(todo, 1):
            print(f"\n[{i}/{len(todo)}] {clip.id} · {clip.seconds:.1f}s · {clip.lang} · {clip.split} set")
            print(f"  model: {clip.draft or '(nothing)'}")
            player.play(dataset.audio_path(clip))
            while True:
                answer = input("  > ").strip()
                key = answer.lower()
                if key == "":
                    if not clip.draft:
                        print("  The model wrote nothing: use e to type it, or x to reject.")
                        continue
                    clip.text, clip.status = clip.draft, "reviewed"
                elif key == "e":
                    fixed = _input_prefilled("  fix: ", clip.text or clip.draft).strip()
                    if not fixed:
                        print("  Empty transcript; use x to reject instead.")
                        continue
                    clip.text, clip.status = fixed, "reviewed"
                elif key == "p":
                    player.play(dataset.audio_path(clip))
                    continue
                elif key == "l":
                    clip.lang = "es" if clip.lang == "en" else "en"
                    print(f"  language: {clip.lang}")
                    dataset.update(clip)
                    continue
                elif key == "x":
                    clip.status = "rejected"
                elif key == "n":
                    break
                elif key == "q":
                    return
                elif len(answer) > 1:
                    clip.text, clip.status = answer, "reviewed"
                else:
                    print(HELP)
                    continue
                dataset.update(clip)
                break
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        player.stop()
        print(summary(dataset.load()))
