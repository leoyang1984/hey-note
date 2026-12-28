"""Global macOS hotkeys via Quartz CGEventTap (swallows matched keys cleanly)."""

from __future__ import annotations

from collections.abc import Callable

import Quartz

KEYCODE_SPACE = 49
KEYCODE_D = 2
KEYCODE_RETURN = 36

_KEYCODE_MAP: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32,
    "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
    "space": KEYCODE_SPACE,
    "return": KEYCODE_RETURN,
    "enter": KEYCODE_RETURN,
}

_MOD_NAME_MAP: dict[str, int] = {
    "option": Quartz.kCGEventFlagMaskAlternate,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "opt": Quartz.kCGEventFlagMaskAlternate,
    "control": Quartz.kCGEventFlagMaskControl,
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "command": Quartz.kCGEventFlagMaskCommand,
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "shift": Quartz.kCGEventFlagMaskShift,
}

_MOD_MASK = (
    Quartz.kCGEventFlagMaskCommand
    | Quartz.kCGEventFlagMaskControl
    | Quartz.kCGEventFlagMaskAlternate
    | Quartz.kCGEventFlagMaskShift
)


def parse_hotkey_spec(spec: str) -> tuple[int, int] | None:
    """Parse a spec like 'option+k' or 'control+space' into (keycode, modifier_flags)."""
    parts = [p.strip().lower() for p in (spec or "").split("+") if p.strip()]
    if len(parts) < 2:
        return None
    flags = 0
    for mod in parts[:-1]:
        bit = _MOD_NAME_MAP.get(mod)
        if bit is None:
            return None
        flags |= bit
    key = _KEYCODE_MAP.get(parts[-1])
    if key is None or flags == 0:
        return None
    return key, flags


def format_hotkey_label(spec: str) -> str:
    """Format a hotkey spec into a compact macOS label (e.g. 'option+k' -> '⌥ K')."""
    parts = [p.strip().lower() for p in (spec or "").split("+") if p.strip()]
    if len(parts) < 2:
        return spec
    sym_map = {
        "control": "⌃", "ctrl": "⌃",
        "option": "⌥", "alt": "⌥", "opt": "⌥",
        "shift": "⇧",
        "command": "⌘", "cmd": "⌘",
    }
    key_map = {"space": "Space", "return": "Return", "enter": "Return"}
    mods = "".join(sym_map.get(p, p.upper()) for p in parts[:-1])
    key = key_map.get(parts[-1], parts[-1].upper())
    return f"{mods} {key}".strip()


def match_hotkey(
    keycode: int,
    flags: int,
    panel_binding: tuple[int, int] | None = None,
) -> str | None:
    """Return action name for configured global hotkeys, or None if unmatched."""
    active_mods = flags & _MOD_MASK
    if panel_binding is not None and (keycode, active_mods) == panel_binding:
        return "quick_panel"
    if active_mods != Quartz.kCGEventFlagMaskAlternate:
        return None
    if keycode == KEYCODE_SPACE:
        return "wake_toggle"
    if keycode == KEYCODE_D:
        return "dictate"
    return None


class GlobalHotkeyManager:
    """Registers Option+Space (wake/toggle), Option+D (dictate), and optional QuickPanel hotkey."""

    def __init__(
        self,
        on_wake_toggle: Callable[[], None],
        on_dictate: Callable[[], None],
        on_quick_panel: Callable[[], None] | None = None,
        panel_hotkey: str = "option+k",
    ) -> None:
        self._on_wake_toggle = on_wake_toggle
        self._on_dictate = on_dictate
        self._on_quick_panel = on_quick_panel
        self._panel_hotkey_spec = panel_hotkey
        self._panel_binding = parse_hotkey_spec(panel_hotkey) if on_quick_panel is not None else None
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
        action = match_hotkey(keycode, flags, panel_binding=self._panel_binding)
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
        if action == "quick_panel" and self._on_quick_panel is not None:
            try:
                self._on_quick_panel()
            except Exception as exc:
                print(f"[Hotkey] quick_panel error: {exc}")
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
        panel_lbl = (
            f" | {format_hotkey_label(self._panel_hotkey_spec)}（文字对话）"
            if self._panel_binding is not None
            else ""
        )
        print(f"[Hotkey] 全局快捷键已启用: ⌥ Space（唤醒/切换） | ⌥ D（语音输入）{panel_lbl}")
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
