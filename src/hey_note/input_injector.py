"""macOS Accessibility clipboard-preserving text injector and send-key trigger."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time

_KEYCODE_C = 8
_KEYCODE_V = 9
_KEYCODE_RETURN = 36

_ACCESSIBILITY_SETTINGS_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
)


def is_accessibility_trusted() -> bool:
    """Return True if this process has macOS Accessibility permission."""
    if sys.platform != "darwin":
        return False
    try:
        as_lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        as_lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(as_lib.AXIsProcessTrusted())
    except Exception:
        return False


def open_accessibility_settings(prompt: bool = True) -> None:
    """Trigger the macOS Accessibility prompt and open System Settings to Accessibility."""
    if sys.platform != "darwin":
        return
    if prompt:
        try:
            as_lib = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            cf = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            cf.CFDictionaryCreateMutable.restype = ctypes.c_void_p
            cf.CFDictionaryCreateMutable.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFDictionarySetValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            key = ctypes.c_void_p.in_dll(as_lib, "kAXTrustedCheckOptionPrompt")
            k_true = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue")
            opts = cf.CFDictionaryCreateMutable(None, 1, None, None)
            if opts:
                cf.CFDictionarySetValue(opts, key, k_true)
                as_lib.AXIsProcessTrustedWithOptions.argtypes = [ctypes.c_void_p]
                as_lib.AXIsProcessTrustedWithOptions.restype = ctypes.c_bool
                as_lib.AXIsProcessTrustedWithOptions(opts)
                cf.CFRelease(opts)
        except Exception:
            pass
    try:
        subprocess.Popen(
            ["open", _ACCESSIBILITY_SETTINGS_URL],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def _wait_modifiers_released(timeout_sec: float = 0.25) -> None:
    """Wait briefly for physical modifier keys (e.g. Option from Option+D) to release."""
    import Quartz

    mask = (
        Quartz.kCGEventFlagMaskAlternate
        | Quartz.kCGEventFlagMaskCommand
        | Quartz.kCGEventFlagMaskControl
        | Quartz.kCGEventFlagMaskShift
    )
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
        if (flags & mask) == 0:
            return
        time.sleep(0.015)


def send_key_combo(keycode: int, command: bool = False) -> None:
    """Post a synthetic macOS keyboard event (optionally with Command held)."""
    import Quartz

    _wait_modifiers_released()
    flags = Quartz.kCGEventFlagMaskCommand if command else 0
    ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
    Quartz.CGEventSetFlags(ev_down, flags)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
    time.sleep(0.02)
    ev_up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
    Quartz.CGEventSetFlags(ev_up, flags)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)


def press_send_key(use_cmd_enter: bool = False) -> tuple[bool, str]:
    """Send Return (or Cmd+Return) to the currently focused input."""
    if not is_accessibility_trusted():
        open_accessibility_settings(prompt=True)
        return False, "accessibility_required"
    try:
        send_key_combo(_KEYCODE_RETURN, command=use_cmd_enter)
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def _snapshot_pasteboard(pb) -> tuple[list[tuple[str, object]], str | None]:
    """Snapshot all current pasteboard item representations safely."""
    saved: list[tuple[str, object]] = []
    fallback_str: str | None = None
    try:
        from AppKit import NSPasteboardTypeString

        fallback_str = pb.stringForType_(NSPasteboardTypeString)
        types = pb.types() or []
        for t in types:
            data = pb.dataForType_(t)
            if data is not None:
                saved.append((t, data))
    except Exception:
        pass
    return saved, fallback_str


def _restore_pasteboard(pb, snapshot: tuple[list[tuple[str, object]], str | None]) -> None:
    """Restore pasteboard contents captured by _snapshot_pasteboard."""
    saved, fallback_str = snapshot
    try:
        from AppKit import NSPasteboardTypeString

        if saved:
            pb.clearContents()
            pb.declareTypes_owner_([t for t, _ in saved], None)
            for t, data in saved:
                pb.setData_forType_(data, t)
        elif fallback_str is not None:
            pb.clearContents()
            pb.setString_forType_(fallback_str, NSPasteboardTypeString)
    except Exception:
        pass


def read_selected_text(timeout_sec: float = 0.25) -> tuple[str | None, str]:
    """Copy currently selected text via Cmd+C while preserving the user's clipboard."""
    if not is_accessibility_trusted():
        open_accessibility_settings(prompt=True)
        return None, "accessibility_required"
    try:
        from AppKit import NSPasteboard, NSPasteboardTypeString

        pb = NSPasteboard.generalPasteboard()
        snapshot = _snapshot_pasteboard(pb)
        before_count = pb.changeCount()

        send_key_combo(_KEYCODE_C, command=True)

        deadline = time.monotonic() + timeout_sec
        changed = False
        while time.monotonic() < deadline:
            if pb.changeCount() != before_count:
                changed = True
                break
            time.sleep(0.015)

        if not changed:
            return "", "empty_selection"

        selected = pb.stringForType_(NSPasteboardTypeString) or ""
        time.sleep(0.025)
        _restore_pasteboard(pb, snapshot)
        cleaned = str(selected).strip()
        if not cleaned:
            return "", "empty_selection"
        return cleaned, "ok"
    except Exception as exc:
        return None, str(exc)


def paste_text_and_maybe_send(
    text: str,
    send: bool = False,
    use_cmd_enter: bool = False,
) -> tuple[bool, str]:
    """Paste text into the currently focused field while preserving existing clipboard content."""
    if not is_accessibility_trusted():
        open_accessibility_settings(prompt=True)
        return False, "accessibility_required"
    cleaned = text.strip()
    if not cleaned:
        if send:
            return press_send_key(use_cmd_enter=use_cmd_enter)
        return True, "ok"

    try:
        from AppKit import NSPasteboard, NSPasteboardTypeString

        pb = NSPasteboard.generalPasteboard()
        snapshot = _snapshot_pasteboard(pb)

        pb.clearContents()
        pb.setString_forType_(cleaned, NSPasteboardTypeString)

        # Allow pasteboard change to propagate before Cmd+V
        time.sleep(0.04)
        send_key_combo(_KEYCODE_V, command=True)
        # Allow Electron / web / native inputs to consume pasted content
        time.sleep(0.20)

        if send:
            send_key_combo(_KEYCODE_RETURN, command=use_cmd_enter)

        time.sleep(0.30)
        _restore_pasteboard(pb, snapshot)

        return True, "ok"
    except Exception as exc:
        return False, str(exc)
