"""macOS Accessibility clipboard-preserving text injector and send-key trigger."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time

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


def send_key_combo(keycode: int, command: bool = False) -> None:
    """Post a synthetic macOS keyboard event (optionally with Command held)."""
    import Quartz

    flags = Quartz.kCGEventFlagMaskCommand if command else 0
    ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
    Quartz.CGEventSetFlags(ev_down, flags)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
    time.sleep(0.015)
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


def paste_text_and_maybe_send(
    text: str,
    send: bool = False,
    use_cmd_enter: bool = False,
) -> tuple[bool, str]:
    """Paste text into the currently focused field while preserving existing clipboard text."""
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
        previous = pb.stringForType_(NSPasteboardTypeString)

        pb.clearContents()
        pb.setString_forType_(cleaned, NSPasteboardTypeString)

        # Allow pasteboard change to propagate before Cmd+V
        time.sleep(0.03)
        send_key_combo(_KEYCODE_V, command=True)
        # Allow Electron / web / native inputs to consume pasted content
        time.sleep(0.12)

        if send:
            send_key_combo(_KEYCODE_RETURN, command=use_cmd_enter)

        time.sleep(0.15)
        if previous is not None:
            pb.clearContents()
            pb.setString_forType_(previous, NSPasteboardTypeString)

        return True, "ok"
    except Exception as exc:
        return False, str(exc)
