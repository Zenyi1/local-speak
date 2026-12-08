"""Compare models on your reviewed test clips: accuracy, speed and memory."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from .audio import load_wav
from .dataset import Dataset
from .engines import make_engine, mlx_peak_memory_bytes, mlx_reset_peak_memory
from .wer import Score, score


def run(
    engine_specs: list[str],
    data_dir: Path | None = None,
    split: str = "test",
    language: str | None = None,
    prompt: str | None = None,
    report_dir: Path = Path("reports"),
) -> None:
    dataset = Dataset(data_dir) if data_dir else Dataset()
    clips = [c for c in dataset.load() if c.status == "reviewed" and c.split == split]
    if not clips:
        print(
            f"No reviewed clips in the {split} set yet. Dictate for a while, then run\n"
            "`local-speak review`. About 1 in 5 reviewed clips goes to the test set."
        )
        return
    audio_secs = sum(c.seconds for c in clips)
    print(f"Evaluating on {len(clips)} {split} clips ({audio_secs / 60:.1f} min of audio)\n")
    audio = {c.id: load_wav(dataset.audio_path(c)) for c in clips}

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in engine_specs:
        engine = make_engine(spec, language, prompt)
        print(f"── {engine.name}")
        mlx_reset_peak_memory()
        t0 = time.monotonic()
        try:
            engine.load()
        except Exception as e:
            print(f"   could not load: {e}\n")
            continue
        load_s = time.monotonic() - t0
        engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up, not timed

        by_lang: dict[str, Score] = {}
        rows = []
        busy = 0.0
        for clip in clips:
            t0 = time.monotonic()
            hyp = engine.transcribe(audio[clip.id])
            busy += time.monotonic() - t0
            s = score(clip.text or "", hyp)
            by_lang[clip.lang] = by_lang.get(clip.lang, Score()) + s
            rows.append((s.wer, clip, hyp))
        peak = mlx_peak_memory_bytes()
        engine.unload()

        total = sum(by_lang.values(), Score())
        speed = audio_secs / busy if busy else float("inf")
        langs = "  ".join(f"{lang}: {s.wer:.1%} ({s.words} words)" for lang, s in sorted(by_lang.items()))
        mem = f"{peak / 1e9:.1f} GB" if peak else "n/a"
        print(f"   WER {total.wer:.1%}  [{langs}]")
        print(f"   {speed:.0f}x faster than real time · load {load_s:.1f}s · peak memory {mem}\n")
        results.append((engine.name, total, by_lang, speed, load_s, mem))

        # Per-clip report, worst first, to see *what kind* of mistakes it makes.
        safe = engine.name.replace("/", "_").replace(":", "_")
        path = report_dir / f"{stamp}_{safe}.md"
        with path.open("w") as f:
            f.write(f"# {engine.name}: WER {total.wer:.1%} on {len(clips)} clips\n\n")
            for wer, clip, hyp in sorted(rows, key=lambda r: -r[0]):
                if wer == 0:
                    continue
                f.write(f"**{clip.id}** ({clip.lang}, WER {wer:.0%})  \n")
                f.write(f"you said: {clip.text}  \nmodel:    {hyp}\n\n")
        print(f"   mistakes written to {path}\n")

    if len(results) > 1:
        print("Summary (lower WER is better):")
        width = max(len(r[0]) for r in results)
        for name, total, _, speed, load_s, mem in sorted(results, key=lambda r: r[1].wer):
            print(f"  {name:<{width}}  WER {total.wer:6.1%}  {speed:5.0f}x real time  {mem}")
