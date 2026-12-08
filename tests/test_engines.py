import threading

import numpy as np

from local_speak.engines import Engine, ManagedEngine


class ThreadRecordingEngine(Engine):
    name = "fake"

    def __init__(self):
        self.threads = []

    def load(self):
        self.threads.append(threading.get_ident())

    def unload(self):
        self.threads.append(threading.get_ident())

    def transcribe(self, audio):
        self.threads.append(threading.get_ident())
        return "ok"


def test_all_model_work_runs_on_one_thread():
    # MLX requires this: a model loaded on one thread can't be used on another.
    engine = ThreadRecordingEngine()
    managed = ManagedEngine(engine, idle_seconds=0)
    managed.preload()  # as on key press
    results = []
    callers = [
        threading.Thread(target=lambda: results.append(managed.transcribe(np.zeros(10))))
        for _ in range(3)
    ]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    managed._loaded = True
    managed.idle_seconds = -1
    managed._worker.submit(managed._unload_if_idle).result()  # as the idle unloader does

    assert results == ["ok", "ok", "ok"]
    assert len(engine.threads) == 5  # load, 3 transcriptions, unload
    assert len(set(engine.threads)) == 1
    assert engine.threads[0] != threading.get_ident()
