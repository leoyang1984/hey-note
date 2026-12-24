"""Minimal non-activating floating capsule HUD for hey-note (AppKit NSPanel)."""

from __future__ import annotations

import math
import time

from AppKit import (
    NSAnimationContext,
    NSColor,
    NSFont,
    NSImage,
    NSImageScaleProportionallyUpOrDown,
    NSImageSymbolConfiguration,
    NSImageView,
    NSLineBreakByTruncatingTail,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSStatusWindowLevel,
    NSTextField,
    NSVisualEffectBlendingModeBehindWindow,
    NSVisualEffectMaterialHUDWindow,
    NSVisualEffectStateActive,
    NSVisualEffectView,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorIgnoresCycle,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
from Foundation import NSTimer

from .app import (
    STATE_DICTATING,
    STATE_LISTENING,
    STATE_SPEAKING,
    STATE_THINKING,
)

_CAPSULE_HEIGHT = 38.0
_MIN_WIDTH = 196.0
_MAX_WIDTH = 380.0
_TOP_MARGIN = 12.0
_ICON_SIZE = 16.0
_PADDING_X = 14.0
_ICON_TEXT_GAP = 8.0

_STATE_STYLE = {
    STATE_LISTENING: ("waveform", "systemTealColor"),
    STATE_DICTATING: ("keyboard.fill", "systemOrangeColor"),
    STATE_THINKING: ("ellipsis.circle", "systemIndigoColor"),
    STATE_SPEAKING: ("speaker.wave.2.fill", "systemBlueColor"),
    "TOAST": ("checkmark.circle.fill", "systemGreenColor"),
}


class CapsulePanel(NSPanel):
    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False


def _tinted_symbol(symbol_name: str, color_attr: str) -> NSImage | None:
    img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol_name, "Hey Note")
    if img is None:
        return None
    color = getattr(NSColor, color_attr, NSColor.labelColor)()
    cfg = NSImageSymbolConfiguration.configurationWithHierarchicalColor_(color)
    if cfg is not None:
        configured = img.imageWithSymbolConfiguration_(cfg)
        if configured is not None:
            return configured
    return img


class FloatingCapsuleHUD:
    """Translucent pill HUD centered near the top of the screen; never steals focus."""

    def __init__(self) -> None:
        self.enabled = True
        self._pulse_timer: NSTimer | None = None
        self._hide_timer: NSTimer | None = None
        self._toast_until = 0.0
        self._pulse_phase = 0.0
        self._visible = False

        style = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        self.panel = CapsulePanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0.0, 0.0, 240.0, _CAPSULE_HEIGHT),
            style,
            2,  # NSBackingStoreBuffered
            False,
        )
        self.panel.setLevel_(NSStatusWindowLevel)
        self.panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorIgnoresCycle
        )
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setHasShadow_(True)
        self.panel.setAlphaValue_(0.0)

        self.bg_view = NSVisualEffectView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, 240.0, _CAPSULE_HEIGHT)
        )
        self.bg_view.setMaterial_(NSVisualEffectMaterialHUDWindow)
        self.bg_view.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
        self.bg_view.setState_(NSVisualEffectStateActive)
        self.bg_view.setWantsLayer_(True)
        layer = self.bg_view.layer()
        if layer is not None:
            layer.setCornerRadius_(_CAPSULE_HEIGHT / 2.0)
            layer.setMasksToBounds_(True)
            layer.setBorderWidth_(1.0)
            layer.setBorderColor_(
                NSColor.separatorColor().colorWithAlphaComponent_(0.35).CGColor()
            )
        self.panel.setContentView_(self.bg_view)

        self.icon_view = NSImageView.alloc().initWithFrame_(
            NSMakeRect(_PADDING_X, (_CAPSULE_HEIGHT - _ICON_SIZE) / 2.0, _ICON_SIZE, _ICON_SIZE)
        )
        self.icon_view.setImageScaling_(NSImageScaleProportionallyUpOrDown)
        self.bg_view.addSubview_(self.icon_view)

        text_x = _PADDING_X + _ICON_SIZE + _ICON_TEXT_GAP
        self.label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(text_x, 9.0, 240.0 - text_x - _PADDING_X, 20.0)
        )
        self.label.setBezeled_(False)
        self.label.setDrawsBackground_(False)
        self.label.setEditable_(False)
        self.label.setSelectable_(False)
        self.label.setUsesSingleLineMode_(True)
        self.label.setLineBreakMode_(NSLineBreakByTruncatingTail)
        self.label.setFont_(NSFont.systemFontOfSize_weight_(13.0, 0.23))  # Medium
        self.label.setTextColor_(NSColor.labelColor())
        self.bg_view.addSubview_(self.label)

    def _stop_pulse(self) -> None:
        if self._pulse_timer is not None:
            self._pulse_timer.invalidate()
            self._pulse_timer = None
        self.icon_view.setAlphaValue_(1.0)

    def _stop_hide_timer(self) -> None:
        if self._hide_timer is not None:
            self._hide_timer.invalidate()
            self._hide_timer = None

    def _start_pulse(self) -> None:
        if self._pulse_timer is not None:
            return
        self._pulse_phase = 0.0
        self._pulse_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            0.12,
            True,
            lambda _t: self._tick_pulse(),
        )

    def _tick_pulse(self) -> None:
        self._pulse_phase += 0.45
        alpha = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(self._pulse_phase))
        self.icon_view.setAlphaValue_(alpha)

    def _layout_for_text(self, text: str) -> None:
        self.label.setStringValue_(text)
        measured = self.label.fittingSize().width
        content_w = _PADDING_X + _ICON_SIZE + _ICON_TEXT_GAP + measured + _PADDING_X + 4.0
        width = max(_MIN_WIDTH, min(_MAX_WIDTH, content_w))

        screen = NSScreen.mainScreen()
        if screen is not None:
            vf = screen.visibleFrame()
            x = vf.origin.x + (vf.size.width - width) / 2.0
            y = vf.origin.y + vf.size.height - _CAPSULE_HEIGHT - _TOP_MARGIN
        else:
            x, y = 400.0, 800.0

        self.panel.setFrame_display_(NSMakeRect(x, y, width, _CAPSULE_HEIGHT), True)
        self.bg_view.setFrame_(NSMakeRect(0.0, 0.0, width, _CAPSULE_HEIGHT))
        text_x = _PADDING_X + _ICON_SIZE + _ICON_TEXT_GAP
        self.label.setFrame_(NSMakeRect(text_x, 9.0, width - text_x - _PADDING_X, 20.0))

    def _fade_in(self) -> None:
        self.panel.orderFrontRegardless()
        if not self._visible:
            self._visible = True
            NSAnimationContext.beginGrouping()
            NSAnimationContext.currentContext().setDuration_(0.16)
            self.panel.animator().setAlphaValue_(1.0)
            NSAnimationContext.endGrouping()
        else:
            self.panel.setAlphaValue_(1.0)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.hide(force=True)

    def show_state(self, state: str, text: str) -> None:
        if not self.enabled:
            return
        self._stop_hide_timer()
        self._toast_until = 0.0
        sym, color_attr = _STATE_STYLE.get(state, ("waveform", "systemTealColor"))
        img = _tinted_symbol(sym, color_attr)
        if img is not None:
            self.icon_view.setImage_(img)
        self._layout_for_text(text)
        self._fade_in()
        self._start_pulse()

    def show_toast(self, text: str, duration: float = 1.4) -> None:
        if not self.enabled:
            return
        self._stop_pulse()
        self._stop_hide_timer()
        sym, color_attr = _STATE_STYLE["TOAST"]
        img = _tinted_symbol(sym, color_attr)
        if img is not None:
            self.icon_view.setImage_(img)
        self._layout_for_text(text)
        self._fade_in()
        self._toast_until = time.monotonic() + duration
        self._hide_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            duration,
            False,
            lambda _t: self._finish_toast(),
        )

    def _finish_toast(self) -> None:
        self._hide_timer = None
        if self._toast_until > 0.0:
            self._toast_until = 0.0
            self.hide(force=True)

    def hide(self, force: bool = False) -> None:
        if not force and self._toast_until > time.monotonic():
            return
        self._stop_pulse()
        self._stop_hide_timer()
        self._toast_until = 0.0
        if not self._visible:
            self.panel.orderOut_(None)
            return
        self._visible = False
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(0.18)
        self.panel.animator().setAlphaValue_(0.0)
        NSAnimationContext.endGrouping()
        self._hide_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            0.20,
            False,
            lambda _t: (
                self.panel.orderOut_(None) if not self._visible else None
            ),
        )
