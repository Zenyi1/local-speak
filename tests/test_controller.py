import queue
import threading
import time

import numpy as np

from local_speak.dictate import Controller
from local_speak.hotkey import Action


class FakeRecorder:
    def __init__(self):
        self.open = False
        self.starts = 0

    def start(self):
        self.open = True
        self.starts += 1

    def stop(self):
        was_open, self.open = self.open, False
        return np.ones(16000, dtype=np.float32) if was_open else np.zeros(0, np.float32)


def make(grace=0.2, min_seconds=0.0):
    rec = FakeRecorder()
    clips, logs = [], []
    c = Controller(rec, clips.append, min_seconds=min_seconds, grace=grace, log=logs.append)
    return c, rec, clips, logs


def feed(c, *actions):
    q = queue.Queue()
    for a in actions[1:]:
        q.put(a)
    c.handle(actions[0], q)
    while not q.empty():
        c.handle(q.get(), q)


def test_normal_release_finishes_without_waiting():
    c, rec, clips, _ = make(grace=5.0)
    feed(c, Action.START)
    assert c.active and rec.open
    t0 = time.monotonic()
    feed(c, Action.PARTIAL, Action.STOP)  # both keys lifted within a moment
    assert time.monotonic() - t0 < 0.5
    assert len(clips) == 1 and not c.active


def test_slip_and_return_keeps_one_recording():
    c, rec, clips, logs = make()
    feed(c, Action.START)
    feed(c, Action.PARTIAL, Action.RESUME)
    assert c.active and rec.open and clips == []
    assert "slipped" in logs[-1]
    feed(c, Action.STOP)
    assert len(clips) == 1 and rec.starts == 1


def test_one_key_held_too_long_finishes():
    c, rec, clips, _ = make(grace=0.05)
    feed(c, Action.START)
    feed(c, Action.PARTIAL)  # nothing else arrives within the grace period
    assert len(clips) == 1 and not c.active
    feed(c, Action.STOP)  # the late full release changes nothing
    assert len(clips) == 1


def test_cancel_discards_audio():
    c, rec, clips, logs = make()
    feed(c, Action.START, Action.CANCEL)
    assert clips == [] and not c.active and not rec.open


def test_too_short_is_ignored():
    c, rec, clips, logs = make(min_seconds=10)
    feed(c, Action.START, Action.STOP)
    assert clips == [] and "too short" in logs[-1]


def test_paste_waits_while_recording():
    # The transcription of dictation #1 finishes while you're holding the
    # keys for dictation #2: it must wait until #2 ends, not paste mid-speech.
    c, rec, clips, _ = make()
    feed(c, Action.START)
    pasted = threading.Event()

    def paster():
        c.not_recording.wait()
        pasted.set()

    threading.Thread(target=paster, daemon=True).start()
    time.sleep(0.1)
    assert not pasted.is_set()
    feed(c, Action.STOP)
    assert pasted.wait(1.0)
