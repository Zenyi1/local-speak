"""Your personal speech dataset: every dictation saved as a clip + transcript.

Layout (default ~/local-speak-data, never inside the repo):
  clips/2026-12-08_14-03-22_a1b2c3.wav
  clips.jsonl   one JSON record per clip:
    id        clip name
    audio     path relative to the data folder
    draft     what the model wrote at the time
    text      your corrected transcript (None until reviewed)
    status    "draft" | "reviewed" | "rejected"
    lang      "en" | "es"
    split     "train" | "test"  (fixed per clip, ~20% test)
    engine, seconds, created
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path(os.environ.get("LOCAL_SPEAK_DATA", Path.home() / "local-speak-data"))
TEST_FRACTION = 5  # 1 in 5 clips goes to the test set


def split_for(clip_id: str) -> str:
    """Stable train/test assignment: a clip never moves between sets."""
    h = int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16)
    return "test" if h % TEST_FRACTION == 0 else "train"


@dataclass
class Clip:
    id: str
    audio: str
    draft: str
    engine: str
    seconds: float
    created: str
    text: str | None = None
    status: str = "draft"
    lang: str = "en"
    split: str = field(default="")

    def __post_init__(self) -> None:
        if not self.split:
            self.split = split_for(self.id)


class Dataset:
    def __init__(self, root: Path = DEFAULT_DATA_DIR) -> None:
        self.root = Path(root).expanduser()
        self.index = self.root / "clips.jsonl"

    @contextlib.contextmanager
    def _locked(self):
        """Dictation (appending) and review (rewriting) may run at the same time."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def load(self) -> list[Clip]:
        if not self.index.exists():
            return []
        clips = []
        with self.index.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    clips.append(Clip(**json.loads(line)))
        return clips

    def update(self, clip: Clip) -> None:
        """Replace one clip's record, keeping any clips added meanwhile."""
        with self._locked():
            clips = [clip if c.id == clip.id else c for c in self.load()]
            self._write(clips)

    def _write(self, clips: list[Clip]) -> None:
        tmp = self.index.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for clip in clips:
                f.write(json.dumps(asdict(clip), ensure_ascii=False) + "\n")
        tmp.replace(self.index)

    def add(self, audio: np.ndarray, draft: str, engine: str, sample_rate: int) -> Clip:
        from .audio import save_wav

        now = dt.datetime.now()
        clip_id = now.strftime("%Y-%m-%d_%H-%M-%S_") + secrets.token_hex(3)
        rel = f"clips/{clip_id}.wav"
        save_wav(self.root / rel, audio, sample_rate)
        clip = Clip(
            id=clip_id,
            audio=rel,
            draft=draft,
            engine=engine,
            seconds=round(len(audio) / sample_rate, 2),
            created=now.isoformat(timespec="seconds"),
        )
        with self._locked(), self.index.open("a") as f:
            f.write(json.dumps(asdict(clip), ensure_ascii=False) + "\n")
        return clip

    def audio_path(self, clip: Clip) -> Path:
        return self.root / clip.audio


def summary(clips: list[Clip]) -> str:
    def minutes(cs):
        return sum(c.seconds for c in cs) / 60

    reviewed = [c for c in clips if c.status == "reviewed"]
    drafts = [c for c in clips if c.status == "draft"]
    lines = [
        f"clips: {len(clips)} total, {len(drafts)} waiting for review ({minutes(drafts):.1f} min)",
    ]
    for split in ("train", "test"):
        for lang in ("en", "es"):
            cs = [c for c in reviewed if c.split == split and c.lang == lang]
            if cs:
                lines.append(f"  reviewed {split}/{lang}: {len(cs)} clips, {minutes(cs):.1f} min")
    return "\n".join(lines)
