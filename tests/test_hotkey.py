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
    assert d.on_flags(OPT) is Action.STOP
    assert d.on_flags(0) is None
    assert not d.recording


def test_either_order_and_releasing_both_at_once():
    d = ChordDetector()
    assert d.on_flags(CMD) is None
    assert d.on_flags(CMD | OPT) is Action.START
    assert d.on_flags(0) is Action.STOP
    # Ready again straight away.
    assert d.on_flags(OPT | CMD) is Action.START


def test_shortcut_with_another_key_cancels():
    d = ChordDetector()
    assert d.on_flags(OPT | CMD) is Action.START
    assert d.on_key_down() is Action.CANCEL  # e.g. Option+Command+Esc
    assert d.on_flags(OPT) is None            # releasing doesn't STOP/paste
    assert d.on_flags(0) is None
    assert d.on_flags(OPT | CMD) is Action.START


def test_no_restart_until_both_keys_released():
    d = ChordDetector()
    d.on_flags(OPT | CMD)
    assert d.on_flags(CMD) is Action.STOP
    assert d.on_flags(CMD | OPT) is None  # Command never let go: don't re-trigger
    assert d.on_flags(0) is None
    assert d.on_flags(CMD | OPT) is Action.START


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
