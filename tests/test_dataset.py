import numpy as np

from local_speak import SAMPLE_RATE
from local_speak.dataset import Dataset, split_for, summary


def test_split_is_stable_and_roughly_one_in_five():
    ids = [f"clip-{i}" for i in range(2000)]
    splits = [split_for(i) for i in ids]
    assert splits == [split_for(i) for i in ids]
    share = splits.count("test") / len(splits)
    assert 0.15 < share < 0.25


def test_add_update_and_reload(tmp_path):
    ds = Dataset(tmp_path)
    audio = (0.1 * np.sin(np.linspace(0, 200, SAMPLE_RATE))).astype(np.float32)
    a = ds.add(audio, "hello there", "parakeet:x", SAMPLE_RATE)
    b = ds.add(audio, "hola", "parakeet:x", SAMPLE_RATE)
    assert ds.audio_path(a).exists()
    assert a.seconds == 1.0

    b.text, b.status, b.lang = "hola, ¿qué tal?", "reviewed", "es"
    ds.update(b)
    c = ds.add(audio, "added during review", "parakeet:x", SAMPLE_RATE)

    clips = {clip.id: clip for clip in ds.load()}
    assert set(clips) == {a.id, b.id, c.id}
    assert clips[b.id].text == "hola, ¿qué tal?"
    assert clips[b.id].lang == "es"
    assert clips[a.id].status == "draft"
    assert "3 total, 2 waiting" in summary(list(clips.values()))


def test_clips_saved_at_the_same_moment_get_distinct_ids(tmp_path):
    ds = Dataset(tmp_path)
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    ids = {ds.add(audio, "x", "e", SAMPLE_RATE).id for _ in range(50)}
    assert len(ids) == 50
