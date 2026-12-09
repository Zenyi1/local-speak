"""Put text into whatever app you're typing in, by pasting it.

The text goes on the clipboard, Cmd+V is sent, and then your previous
clipboard contents (text, images, files...) are put back. Sending Cmd+V
needs the Accessibility permission.
"""

from __future__ import annotations

import threading
import time

from .hotkey import OWN_EVENT_MARKER

KEYCODE_V = 9  # kVK_ANSI_V; physical key position, so it's "V" on QWERTY layouts


def _modifiers_held() -> bool:
    import Quartz

    flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
    return bool(flags & (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskAlternate))


def _send_cmd_v() -> None:
    import Quartz

    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    for key_down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(source, KEYCODE_V, key_down)
        Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventSetIntegerValueField(
            event, Quartz.kCGEventSourceUserData, OWN_EVENT_MARKER
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _snapshot(pasteboard) -> list[dict]:
    saved = []
    for item in pasteboard.pasteboardItems() or []:
        data = {}
        for kind in item.types():
            value = item.dataForType_(kind)
            if value is not None:
                data[kind] = value
        saved.append(data)
    return saved


def _restore(pasteboard, saved: list[dict]) -> None:
    from AppKit import NSPasteboardItem

    pasteboard.clearContents()
    items = []
    for data in saved:
        item = NSPasteboardItem.alloc().init()
        for kind, value in data.items():
            item.setData_forType_(value, kind)
        items.append(item)
    if items:
        pasteboard.writeObjects_(items)


def paste_text(
    text: str,
    restore_clipboard: bool = True,
    restore_delay: float = 0.5,
    not_recording: threading.Event | None = None,
) -> None:
    from AppKit import NSPasteboard, NSPasteboardTypeString

    # Never paste into the middle of a new dictation: if you're holding the
    # keys again already, wait (asleep, no polling) until you let go.
    if not_recording is not None:
        not_recording.wait()

    # Then wait briefly until both keys are up, so the paste isn't read as
    # Option+Command+V, which means something else in some apps.
    deadline = time.monotonic() + 2.0
    while _modifiers_held() and time.monotonic() < deadline:
        time.sleep(0.02)

    pasteboard = NSPasteboard.generalPasteboard()
    saved = _snapshot(pasteboard) if restore_clipboard else []

    pasteboard.clearContents()
    pasteboard.setString_forType_(text, NSPasteboardTypeString)
    our_change = pasteboard.changeCount()
    _send_cmd_v()

    if restore_clipboard:
        # Give the app time to read the clipboard before restoring it; skip
        # restoring if you copied something new in the meantime.
        time.sleep(restore_delay)
        if pasteboard.changeCount() == our_change:
            _restore(pasteboard, saved)
