from local_speak.hotkey import (
    FLAG_COMMAND as CMD,
    FLAG_CONTROL as CTRL,
    FLAG_OPTION as OPT,
    FLAG_SHIFT as SHIFT,
    Action,
    ChordDetector,
)


def test_hold_and_release_records():
    d = ChordDetector()
    assert d.on_flags(OPT) is None
    assert d.on_flags(OPT | CMD) is Action.START
    assert d.recording
    assert d.on_flags(OPT) is Action.PARTIAL  # one key up: maybe the end
    assert d.recording
    assert d.on_flags(0) is Action.STOP
    assert not d.recording


def test_either_order_and_releasing_both_at_once():
    d = ChordDetector()
    assert d.on_flags(CMD) is None
    assert d.on_flags(CMD | OPT) is Action.START
    assert d.on_flags(0) is Action.STOP
    # Ready again straight away.
    assert d.on_flags(OPT | CMD) is Action.START


def test_a_key_slipping_and_coming_back_resumes():
    d = ChordDetector()
    d.on_flags(OPT | CMD)
    assert d.on_flags(CMD) is Action.PARTIAL
    assert d.on_flags(CMD | OPT) is Action.RESUME
    assert d.recording
    assert d.on_flags(OPT) is Action.PARTIAL
    assert d.on_flags(0) is Action.STOP


def test_shortcut_with_another_key_cancels():
    d = ChordDetector()
    assert d.on_flags(OPT | CMD) is Action.START
    assert d.on_key_down() is Action.CANCEL  # e.g. Option+Command+Esc
    assert d.on_flags(OPT) is None            # releasing doesn't STOP/paste
    assert d.on_flags(0) is None
    assert d.on_flags(OPT | CMD) is Action.START


def test_key_pressed_while_one_key_is_up_cancels():
    d = ChordDetector()
    d.on_flags(OPT | CMD)
    d.on_flags(CMD)
    assert d.on_key_down() is Action.CANCEL  # e.g. Cmd+Tab right after


def test_shift_or_control_never_start_and_cancel():
    d = ChordDetector()
    assert d.on_flags(OPT | CMD | SHIFT) is None
    assert d.on_flags(OPT | CMD) is None  # still blocked until released
    assert d.on_flags(0) is None
    assert d.on_flags(OPT | CMD) is Action.START
    assert d.on_flags(OPT | CMD | CTRL) is Action.CANCEL


def test_typing_while_idle_is_ignored():
    d = ChordDetector()
    assert d.on_key_down() is None
    assert d.on_flags(CMD) is None
    assert d.on_key_down() is None  # Cmd+C etc.
    assert d.on_flags(0) is None
