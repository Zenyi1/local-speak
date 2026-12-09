"""Push-to-talk chord detection: hold Option+Command to talk, release to stop.

`ChordDetector` is pure logic (no macOS imports) so it can be unit-tested.
`run_event_tap` wires it to macOS keyboard events through a listen-only
Quartz event tap, which needs the Input Monitoring permission.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable

# Modifier bits from CGEventFlags (CoreGraphics/CGEventTypes.h).
FLAG_SHIFT = 0x00020000
FLAG_CONTROL = 0x00040000
FLAG_OPTION = 0x00080000
FLAG_COMMAND = 0x00100000


# Marker put on the Cmd+V events we send ourselves (see paste.py), so the
# hotkey listener can tell them apart from your own key presses.
OWN_EVENT_MARKER = 0x6C6F636C  # "locl"


class Action(Enum):
    START = "start"      # chord pressed: start recording
    PARTIAL = "partial"  # one of the two keys let go: maybe a slip, maybe the end
    RESUME = "resume"    # the key came back: it was a slip, keep recording
    STOP = "stop"        # both keys released: transcribe and paste
    CANCEL = "cancel"    # chord was part of another shortcut: throw the audio away


class _State(Enum):
    IDLE = 0
    RECORDING = 1
    PARTIAL = 2  # recording, but one key is up
    BLOCKED = 3  # cancelled; wait until Option and Command are both released


class ChordDetector:
    """Turns modifier/key events into actions.

    - Option+Command held down, with no Shift or Control: START.
    - One of them lifted: PARTIAL. Pressed again: RESUME. The caller decides
      how long to wait for a RESUME before treating it as the end, so a
      finger slipping during a long dictation doesn't cut it off.
    - Both released: STOP.
    - Any other key pressed while held (e.g. Option+Command+Esc), or Shift or
      Control added: CANCEL, so ordinary shortcuts never paste stray text.
    """

    def __init__(self) -> None:
        self._state = _State.IDLE

    @property
    def recording(self) -> bool:
        return self._state in (_State.RECORDING, _State.PARTIAL)

    def on_flags(self, flags: int) -> Action | None:
        chord = bool(flags & FLAG_OPTION) and bool(flags & FLAG_COMMAND)
        others = bool(flags & (FLAG_SHIFT | FLAG_CONTROL))
        any_held = bool(flags & (FLAG_OPTION | FLAG_COMMAND))

        if self._state is _State.IDLE:
            if chord and not others:
                self._state = _State.RECORDING
                return Action.START
            if chord and others:
                self._state = _State.BLOCKED
            return None

        if self._state in (_State.RECORDING, _State.PARTIAL):
            if others:
                self._state = _State.BLOCKED
                return Action.CANCEL
            if not any_held:
                self._state = _State.IDLE
                return Action.STOP
            if not chord and self._state is _State.RECORDING:
                self._state = _State.PARTIAL
                return Action.PARTIAL
            if chord and self._state is _State.PARTIAL:
                self._state = _State.RECORDING
                return Action.RESUME
            return None

        # BLOCKED: only re-arm once both keys are fully released, so releasing
        # and re-pressing just one of them doesn't start a new recording.
        if not any_held:
            self._state = _State.IDLE
        return None

    def on_key_down(self) -> Action | None:
        if self.recording:
            self._state = _State.BLOCKED
            return Action.CANCEL
        return None


def run_event_tap(handle: Callable[[Action], None]) -> None:
    """Listen to keyboard events forever, calling `handle` for each action.

    Runs on the calling (main) thread. `handle` must return quickly: hand the
    real work to another thread.
    """
    import Quartz
    from CoreFoundation import (
        CFMachPortCreateRunLoopSource,
        CFRunLoopAddSource,
        CFRunLoopGetCurrent,
        CFRunLoopRunInMode,
        kCFRunLoopCommonModes,
        kCFRunLoopDefaultMode,
    )

    detector = ChordDetector()
    tap_ref: list = []

    def callback(proxy, event_type, event, refcon):
        if event_type in (
            Quartz.kCGEventTapDisabledByTimeout,
            Quartz.kCGEventTapDisabledByUserInput,
        ):
            # macOS switches a tap off if it is ever slow; switch it back on.
            if tap_ref:
                Quartz.CGEventTapEnable(tap_ref[0], True)
            return event
        marker = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData)
        if marker == OWN_EVENT_MARKER:
            return event  # our own paste keystroke, not you
        if event_type == Quartz.kCGEventFlagsChanged:
            action = detector.on_flags(Quartz.CGEventGetFlags(event))
        elif event_type == Quartz.kCGEventKeyDown:
            action = detector.on_key_down()
        else:
            action = None
        if action is not None:
            handle(action)
        return event

    mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged) | Quartz.CGEventMaskBit(
        Quartz.kCGEventKeyDown
    )
    tap = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap,
        Quartz.kCGHeadInsertEventTap,
        Quartz.kCGEventTapOptionListenOnly,
        mask,
        callback,
        None,
    )
    if tap is None:
        raise PermissionError(
            "Can't listen to the keyboard. Give your terminal app the Input "
            "Monitoring permission (System Settings > Privacy & Security > "
            "Input Monitoring), then quit and reopen the terminal."
        )
    tap_ref.append(tap)
    source = CFMachPortCreateRunLoopSource(None, tap, 0)
    CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes)
    Quartz.CGEventTapEnable(tap, True)

    # Run in short slices so Ctrl+C in the terminal still works.
    while True:
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.5, False)
