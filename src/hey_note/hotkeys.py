"""Global macOS hotkeys via Quartz CGEventTap (swallows matched keys cleanly)."""

from __future__ import annotations

from collections.abc import Callable

import Quartz

KEYCODE_SPACE = 49
KEYCODE_D = 2

_MOD_MASK = (
    Quartz.kCGEventFlagMaskCommand
    | Quartz.kCGEventFlagMaskControl
    | Quartz.kCGEventFlagMaskAlternate
    | Quartz.kCGEventFlagMaskShift
)


def match_hotkey(keycode: int, flags: int) -> str | None:
    """Return action name for Option-only hotkeys, or None if unmatched."""
    if (flags & _MOD_MASK) != Quartz.kCGEventFlagMaskAlternate:
        return None
    if keycode == KEYCODE_SPACE:
        return "wake_toggle"
    if keycode == KEYCODE_D:
        return "dictate"
    return None


class GlobalHotkeyManager:
    """Registers Option+Space (wake/toggle) and Option+D (voice dictate) globally."""

    def __init__(
        self,
        on_wake_toggle: Callable[[], None],
        on_dictate: Callable[[], None],
    ) -> None:
        self._on_wake_toggle = on_wake_toggle
        self._on_dictate = on_dictate
        self._tap = None
        self._runloop_source = None
        self._callback_ref = None

    @property
    def active(self) -> bool:
        return self._tap is not None

    def _callback(self, proxy, event_type, event, refcon):
        if event_type in (
            Quartz.kCGEventTapDisabledByTimeout,
            Quartz.kCGEventTapDisabledByUserInput,
        ):
            if self._tap is not None:
                Quartz.CGEventTapEnable(self._tap, True)
            return event

        if event_type != Quartz.kCGEventKeyDown:
            return event

        keycode = int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
        flags = int(Quartz.CGEventGetFlags(event))
        action = match_hotkey(keycode, flags)
        if action is None:
            return event
        is_repeat = int(
            Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat)
        )
        if is_repeat != 0:
            return None
        if action == "wake_toggle":
            try:
                self._on_wake_toggle()
            except Exception as exc:
                print(f"[Hotkey] wake_toggle error: {exc}")
            return None
        if action == "dictate":
            try:
                self._on_dictate()
            except Exception as exc:
                print(f"[Hotkey] dictate error: {exc}")
            return None
        return event

    def start(self) -> bool:
        """Create and attach CGEventTap to current CFRunLoop. Returns False if unavailable."""
        if self._tap is not None:
            return True
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
        self._callback_ref = self._callback
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGHIDEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionDefault,
            mask,
            self._callback_ref,
            None,
        )
        if tap is None:
            return False

        source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
        if source is None:
            return False

        self._tap = tap
        self._runloop_source = source
        Quartz.CFRunLoopAddSource(
            Quartz.CFRunLoopGetCurrent(),
            source,
            Quartz.kCFRunLoopCommonModes,
        )
        Quartz.CGEventTapEnable(tap, True)
        print("[Hotkey] 全局快捷键已启用: ⌥ Space（唤醒/切换） | ⌥ D（语音输入）")
        return True

    def ensure_started(self) -> bool:
        if self._tap is not None:
            return True
        return self.start()

    def stop(self) -> None:
        if self._tap is not None:
            try:
                Quartz.CGEventTapEnable(self._tap, False)
            except Exception:
                pass
        if self._runloop_source is not None:
            try:
                Quartz.CFRunLoopRemoveSource(
                    Quartz.CFRunLoopGetCurrent(),
                    self._runloop_source,
                    Quartz.kCFRunLoopCommonModes,
                )
            except Exception:
                pass
        self._tap = None
        self._runloop_source = None
        self._callback_ref = None
