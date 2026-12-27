"""macOS Accessibility clipboard-preserving text injector and send-key trigger."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import ctypes
import subprocess
import sys
import threading
import time

_KEYCODE_Z = 6
_KEYCODE_C = 8
_KEYCODE_V = 9
_KEYCODE_RETURN = 36
_PASTE_LOCK = threading.Lock()

DEFAULT_UNDO_WINDOW_SEC = 25.0

_TERMINAL_APP_EXACT = frozenset(
    {
        "terminal",
        "终端",
        "iterm",
        "iterm2",
        "warp",
        "ghostty",
        "com.mitchellh.ghostty",
        "alacritty",
        "kitty",
        "wezterm",
        "foot",
        "hyper",
        "tabby",
        "rio",
        "cmux",
    }
)
_TERMINAL_APP_SUBSTRINGS = (
    "iterm",
    "ghostty",
    "alacritty",
    "wezterm",
    "terminal",
    "终端",
)


def is_terminal_app(app_name: str) -> bool:
    """Return True if app_name matches a known terminal emulator where Cmd+Z cannot undo paste."""
    lowered = app_name.strip().lower()
    if not lowered:
        return False
    return lowered in _TERMINAL_APP_EXACT or any(
        sub in lowered for sub in _TERMINAL_APP_SUBSTRINGS
    )


@dataclass(frozen=True)
class InjectionRecord:
    app_name: str
    timestamp: float
    sent: bool
    raw_text: str
    final_text: str


class LastInjectionTracker:
    """Tracks the most recent voice injection for single-shot, guarded Cmd+Z undo."""

    def __init__(
        self,
        undo_window_sec: float = DEFAULT_UNDO_WINDOW_SEC,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.undo_window_sec = undo_window_sec
        self._now = now_fn
        self._lock = threading.Lock()
        self._record: InjectionRecord | None = None

    def record(
        self,
        app_name: str,
        raw_text: str,
        final_text: str,
        sent: bool,
    ) -> None:
        with self._lock:
            self._record = InjectionRecord(
                app_name=app_name.strip(),
                timestamp=self._now(),
                sent=sent,
                raw_text=raw_text,
                final_text=final_text,
            )

    def mark_sent(self) -> None:
        with self._lock:
            if self._record is not None:
                self._record = InjectionRecord(
                    app_name=self._record.app_name,
                    timestamp=self._now(),
                    sent=True,
                    raw_text=self._record.raw_text,
                    final_text=self._record.final_text,
                )

    def check_undo(self, current_app: str) -> tuple[bool, str, InjectionRecord | None]:
        with self._lock:
            rec = self._record
            if rec is None or (self._now() - rec.timestamp) > self.undo_window_sec:
                self._record = None
                return False, "none", None
            if rec.sent:
                return False, "already_sent", rec
            if is_terminal_app(current_app) or is_terminal_app(rec.app_name):
                return False, "terminal_unsupported", rec
            prev = rec.app_name.strip().lower()
            cur = current_app.strip().lower()
            if prev and cur and cur != prev:
                return False, "app_changed", rec
            return True, "ok", rec

    def consume_undo(self) -> InjectionRecord | None:
        with self._lock:
            rec = self._record
            self._record = None
            return rec

    def latest_timestamp(self) -> float | None:
        with self._lock:
            rec = self._record
            if rec is None or rec.sent or (self._now() - rec.timestamp) > self.undo_window_sec:
                return None
            return rec.timestamp

    def clear(self) -> None:
        with self._lock:
            self._record = None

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


def press_undo_key() -> tuple[bool, str]:
    """Send Cmd+Z to the currently focused input."""
    if not is_accessibility_trusted():
        open_accessibility_settings(prompt=True)
        return False, "accessibility_required"
    try:
        send_key_combo(_KEYCODE_Z, command=True)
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


_CHROMIUM_BROWSERS = frozenset({"google chrome", "chrome", "arc", "microsoft edge", "brave browser"})


def get_frontmost_context(timeout_sec: float = 1.2) -> dict[str, str]:
    """Best-effort frontmost app name, window title, and browser page URL/title (0 token)."""
    ctx = {"app_name": "", "window_title": "", "url": "", "page_title": ""}
    if sys.platform != "darwin":
        return ctx
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        app_name = str(app.localizedName() or "").strip() if app is not None else ""
        ctx["app_name"] = app_name
    except Exception:
        return ctx

    low = app_name.lower()
    script = ""
    if low == "safari":
        script = (
            'tell application "Safari"\n'
            '  if (count of documents) > 0 then\n'
            '    return (URL of front document) & "\t" & (name of front document)\n'
            '  end if\n'
            'end tell'
        )
    elif low in _CHROMIUM_BROWSERS:
        script = (
            f'tell application "{app_name}"\n'
            '  if (count of windows) > 0 then\n'
            '    return (URL of active tab of front window) & "\t" & (title of active tab of front window)\n'
            '  end if\n'
            'end tell'
        )
    if not script:
        return ctx

    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            if "\t" in raw:
                url, title = raw.split("\t", 1)
                ctx["url"] = url.strip()
                ctx["page_title"] = title.strip()
                ctx["window_title"] = title.strip()
            elif raw:
                ctx["url"] = raw
    except Exception:
        pass
    return ctx


def read_selection_with_context(timeout_sec: float = 0.25) -> tuple[dict[str, str] | None, str]:
    """Read selected text via clipboard-preserving Cmd+C plus frontmost app/browser source context."""
    ctx = get_frontmost_context()
    selected, reason = read_selected_text(timeout_sec=timeout_sec)
    if reason == "accessibility_required":
        return None, reason
    if not selected or reason != "ok":
        return ctx, reason or "empty_selection"
    return {
        "text": selected,
        "app_name": ctx["app_name"],
        "window_title": ctx["window_title"],
        "url": ctx["url"],
        "page_title": ctx["page_title"],
    }, "ok"


def paste_text_and_maybe_send(
    text: str,
    send: bool = False,
    use_cmd_enter: bool = False,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[bool, str]:
    """Paste text into the currently focused field while preserving existing clipboard content."""
    if cancelled():
        return False, "turn_cancelled"
    if not is_accessibility_trusted():
        open_accessibility_settings(prompt=True)
        return False, "accessibility_required"
    cleaned = text.strip()
    if not cleaned:
        if send:
            if cancelled():
                return False, "turn_cancelled"
            return press_send_key(use_cmd_enter=use_cmd_enter)
        return True, "ok"

    try:
        from AppKit import NSPasteboard, NSPasteboardTypeString

        with _PASTE_LOCK:
            if cancelled():
                return False, "turn_cancelled"
            pb = NSPasteboard.generalPasteboard()
            snapshot = _snapshot_pasteboard(pb)
            pb.clearContents()
            pb.setString_forType_(cleaned, NSPasteboardTypeString)
            written = pb.changeCount()
            try:
                # Wait for the clipboard change, then for the target to consume Cmd+V.
                time.sleep(0.04)
                if cancelled():
                    return False, "turn_cancelled"
                send_key_combo(_KEYCODE_V, command=True)
                time.sleep(0.20)
                if cancelled():
                    return False, "turn_cancelled"
                if send:
                    send_key_combo(_KEYCODE_RETURN, command=use_cmd_enter)
                time.sleep(0.30)
                return True, "ok"
            finally:
                if pb.changeCount() == written:
                    _restore_pasteboard(pb, snapshot)
    except Exception as exc:
        return False, str(exc)
