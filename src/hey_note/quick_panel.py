"""Lightweight summonable native macOS text interaction panel (Raycast Quick AI style)."""

from __future__ import annotations

from collections.abc import Callable
import os
import threading
import time
from urllib.parse import urlparse

import objc
from AppKit import (
    NSApplication,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSBezelStyleRounded,
    NSButton,
    NSColor,
    NSEdgeInsetsMake,
    NSEvent,
    NSEventModifierFlagCommand,
    NSEventModifierFlagShift,
    NSFloatingWindowLevel,
    NSFont,
    NSImage,
    NSImageResizingModeStretch,
    NSMakeRect,
    NSObject,
    NSPanel,
    NSPasteboard,
    NSPasteboardTypeString,
    NSScreen,
    NSScrollView,
    NSTextField,
    NSTextView,
    NSVisualEffectBlendingModeBehindWindow,
    NSVisualEffectMaterialPopover,
    NSVisualEffectStateActive,
    NSVisualEffectView,
    NSViewWidthSizable,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskResizable,
)
from PyObjCTools import AppHelper

from .input_injector import (
    capture_quick_context_sync,
    enrich_context_with_browser_async,
    read_selection_with_context,
)
from .interaction import ContextSnapshot, TurnCallbacks, TurnRequest
from .markdown_render import render_transcript_attributed

PANEL_CORNER_RADIUS = 14.0


def _make_rounded_mask_image(radius: float = PANEL_CORNER_RADIUS) -> NSImage:
    """Create a stretchable rounded mask image so NSVisualEffectView clips cleanly with no white corners."""
    edge = radius * 2.0 + 2.0
    img = NSImage.alloc().initWithSize_((edge, edge))
    img.lockFocus()
    try:
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(NSMakeRect(0.0, 0.0, edge, edge))
        NSColor.blackColor().set()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(0.0, 0.0, edge, edge),
            radius,
            radius,
        ).fill()
    finally:
        img.unlockFocus()
    img.setCapInsets_(NSEdgeInsetsMake(radius, radius, radius, radius))
    img.setResizingMode_(NSImageResizingModeStretch)
    return img

PANEL_WIDTH = 680.0
MIN_PANEL_WIDTH = 480.0
MAX_PANEL_WIDTH = 1280.0
MAX_PANEL_HEIGHT = 960.0
COMPACT_HEIGHT = 118.0
EXPANDED_MAX_HEIGHT = 540.0
PAD = 14.0
KEYCODE_ESC = 53
KEYCODE_RETURN = 36
KEYCODE_ENTER = 76
SESSION_IDLE_RESET_SEC = 1800.0


def _short_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc
        return host.removeprefix("www.") or url[:24]
    except Exception:
        return url[:24]


def _screen_for_mouse():
    mouse = NSEvent.mouseLocation()
    for scr in NSScreen.screens() or []:
        f = scr.frame()
        if f.origin.x <= mouse.x <= f.origin.x + f.size.width and f.origin.y <= mouse.y <= f.origin.y + f.size.height:
            return scr
    return NSScreen.mainScreen()


class QuickPanelWindow(NSPanel):
    """Focusable borderless floating NSPanel that handles Edit shortcuts in Accessory apps."""

    def initWithContentRect_styleMask_backing_defer_(self, rect, style, backing, defer):
        self = objc.super(QuickPanelWindow, self).initWithContentRect_styleMask_backing_defer_(
            rect, style, backing, defer
        )
        if self is not None:
            self._controller = None
        return self

    def canBecomeKeyWindow(self) -> bool:
        return True

    def canBecomeMainWindow(self) -> bool:
        return True

    def _input_has_marked_text(self) -> bool:
        ctrl = getattr(self, "_controller", None)
        if ctrl is None:
            return False
        return bool(ctrl.has_marked_ime_text())

    def performKeyEquivalent_(self, event) -> bool:
        ctrl = getattr(self, "_controller", None)
        flags = int(event.modifierFlags())
        cmd = bool(flags & NSEventModifierFlagCommand)
        shift = bool(flags & NSEventModifierFlagShift)
        from AppKit import NSEventModifierFlagOption, NSEventModifierFlagControl
        opt = bool(flags & NSEventModifierFlagOption)
        ctrl_mod = bool(flags & NSEventModifierFlagControl)
        key = str(event.charactersIgnoringModifiers() or "").lower()
        keycode = int(event.keyCode())

        # Always let active IME composition consume Esc/Return/shortcuts first.
        if keycode == KEYCODE_ESC:
            if self._input_has_marked_text():
                return objc.super(QuickPanelWindow, self).performKeyEquivalent_(event)
            if ctrl is not None:
                ctrl.hide_panel(restore_focus=True)
            return True

        if cmd and not opt and not ctrl_mod and not self._input_has_marked_text():
            if key == ".":
                if ctrl is not None:
                    ctrl.cancel_active_task()
                return True
            if key == "n":
                if ctrl is not None:
                    ctrl.new_session()
                return True
            if key == "m":
                if ctrl is not None:
                    ctrl.toggle_voice_input()
                return True
            if key == "s":
                if ctrl is not None:
                    ctrl.save_last_reply_to_note()
                return True
            if shift and key == "c":
                if ctrl is not None:
                    ctrl.copy_last_reply()
                return True

        # Standard text editing shortcuts inside LSUIElement / Accessory apps.
        if cmd and key in ("a", "c", "v", "x", "z"):
            app = NSApplication.sharedApplication()
            action_map = {
                "a": "selectAll:",
                "c": "copy:",
                "v": "paste:",
                "x": "cut:",
                "z": "redo:" if shift else "undo:",
            }
            if app.sendAction_to_from_(action_map[key], None, self):
                return True

        return objc.super(QuickPanelWindow, self).performKeyEquivalent_(event)


class QuickPanelDelegate(NSObject):
    """Receives NSTextField / button events on the main thread."""

    def initWithController_(self, controller):
        self = objc.super(QuickPanelDelegate, self).init()
        if self is None:
            return None
        self.controller = controller
        return self

    def control_textView_doCommandBySelector_(self, control, text_view, selector) -> bool:
        sel_name = str(selector)
        has_marked = False
        try:
            has_marked = bool(text_view.hasMarkedText())
        except Exception:
            has_marked = False
        if has_marked:
            return False
        if sel_name == "insertNewline:":
            self.controller.submit_input()
            return True
        if sel_name == "cancelOperation:":
            self.controller.hide_panel(restore_focus=True)
            return True
        return False

    def onSendOrStop_(self, sender) -> None:
        self.controller.handle_send_or_stop()

    def onVoice_(self, sender) -> None:
        self.controller.toggle_voice_input()

    def onRemoveSelection_(self, sender) -> None:
        self.controller.remove_selection_chip()

    def onRemovePage_(self, sender) -> None:
        self.controller.remove_page_chip()

    def onRecapture_(self, sender) -> None:
        self.controller.recapture_context()

    def onGrabSelection_(self, sender) -> None:
        self.controller.grab_selection_fallback()

    def onCopy_(self, sender) -> None:
        self.controller.copy_last_reply()

    def onSaveNote_(self, sender) -> None:
        self.controller.save_last_reply_to_note()

    def onSpeak_(self, sender) -> None:
        self.controller.toggle_speak_last_reply()

    def onNewSession_(self, sender) -> None:
        self.controller.new_session()

    def onConfirmTool_(self, sender) -> None:
        self.controller.respond_confirmation(True)

    def onCancelTool_(self, sender) -> None:
        self.controller.respond_confirmation(False)

    def windowDidResize_(self, notification) -> None:
        self.controller.on_window_resized()


class QuickTextPanelController:
    """Manages a native floating QuickPanel with context chips, streaming text, and focus restore."""

    def __init__(
        self,
        get_daemon: Callable[[], object | None],
        on_visibility_change: Callable[[bool], None] | None = None,
    ) -> None:
        self._get_daemon = get_daemon
        self._on_visibility_change = on_visibility_change
        self.is_visible = False
        self._is_generating = False
        self._is_listening_voice = False
        self._is_speaking = False
        self._last_input_was_voice = False
        self._prev_app = None
        self._context = ContextSnapshot()
        self._transcript_entries: list[tuple[str, str]] = []  # (role, text)
        self._current_reply_buf = ""
        self._last_reply = ""
        self._last_active_ts = 0.0
        self._pending_confirm_tool = ""
        self._pending_confirm_msg = ""
        self._confirm_created_at = 0.0
        self._active_request_id = 0
        self._grab_seq = 0
        self._status_text = ""
        self._panel_width = PANEL_WIDTH
        self._user_expanded_height: float | None = None
        self._programmatic_resize = False

        self._delegate = QuickPanelDelegate.alloc().initWithController_(self)
        self._panel: QuickPanelWindow | None = None
        self._effect_view: NSVisualEffectView | None = None
        self._sel_chip_btn: NSButton | None = None
        self._page_chip_btn: NSButton | None = None
        self._err_label: NSTextField | None = None
        self._recapture_btn: NSButton | None = None
        self._grab_sel_btn: NSButton | None = None
        self._input_field: NSTextField | None = None
        self._voice_btn: NSButton | None = None
        self._send_btn: NSButton | None = None
        self._status_label: NSTextField | None = None
        self._scroll_view: NSScrollView | None = None
        self._output_view: NSTextView | None = None
        self._confirm_label: NSTextField | None = None
        self._confirm_yes_btn: NSButton | None = None
        self._confirm_no_btn: NSButton | None = None
        self._copy_btn: NSButton | None = None
        self._save_btn: NSButton | None = None
        self._speak_btn: NSButton | None = None
        self._new_btn: NSButton | None = None
        self._footer_label: NSTextField | None = None

    def _build_ui(self) -> None:
        if self._panel is not None:
            return
        style = NSWindowStyleMaskBorderless | NSWindowStyleMaskResizable
        panel = QuickPanelWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, self._panel_width, COMPACT_HEIGHT),
            style,
            NSBackingStoreBuffered,
            False,
        )
        panel._controller = self
        panel.setDelegate_(self._delegate)
        panel.setMinSize_((MIN_PANEL_WIDTH, COMPACT_HEIGHT))
        panel.setMaxSize_((MAX_PANEL_WIDTH, MAX_PANEL_HEIGHT))
        panel.setMovableByWindowBackground_(True)
        panel.setLevel_(NSFloatingWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        effect = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, self._panel_width, COMPACT_HEIGHT))
        effect.setMaterial_(NSVisualEffectMaterialPopover)
        effect.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
        effect.setState_(NSVisualEffectStateActive)
        effect.setMaskImage_(_make_rounded_mask_image(PANEL_CORNER_RADIUS))
        effect.setWantsLayer_(True)
        layer = effect.layer()
        if layer is not None:
            layer.setCornerRadius_(PANEL_CORNER_RADIUS)
            layer.setMasksToBounds_(True)
            layer.setBorderWidth_(0.75)
            layer.setBorderColor_(
                NSColor.separatorColor().colorWithAlphaComponent_(0.35).CGColor()
            )
        panel.setContentView_(effect)

        # Context chip buttons (compact top strip)
        self._sel_chip_btn = self._make_btn("", "onRemoveSelection:", effect)
        self._page_chip_btn = self._make_btn("", "onRemovePage:", effect)
        self._err_label = self._make_label("", 11.0, NSColor.systemOrangeColor(), effect)
        self._grab_sel_btn = self._make_btn("抓选区", "onGrabSelection:", effect)
        self._recapture_btn = self._make_btn("↻", "onRecapture:", effect)

        # Input row
        inp = NSTextField.alloc().initWithFrame_(NSMakeRect(PAD, 0, PANEL_WIDTH - 190, 32))
        inp.setPlaceholderString_("问露西…（Enter 发送 · ⌘M 语音 · Esc 隐藏）")
        inp.setFont_(NSFont.systemFontOfSize_(14.0))
        inp.setFocusRingType_(1)  # NSFocusRingTypeNone
        inp.setBezeled_(True)
        inp.setDrawsBackground_(True)
        inp.setDelegate_(self._delegate)
        effect.addSubview_(inp)
        self._input_field = inp

        self._voice_btn = self._make_btn("语音", "onVoice:", effect)
        self._send_btn = self._make_btn("发送", "onSendOrStop:", effect)
        self._send_btn.setKeyEquivalent_("")

        # Status line
        self._status_label = self._make_label("", 11.5, NSColor.secondaryLabelColor(), effect)

        # Expandable scrollable output view
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(PAD, 42, self._panel_width - PAD * 2, 220))
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(False)
        scroll.setBorderType_(0)
        tv = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, self._panel_width - PAD * 2 - 12, 220))
        tv.setEditable_(False)
        tv.setSelectable_(True)
        tv.setDrawsBackground_(False)
        tv.setHorizontallyResizable_(False)
        tv.setVerticallyResizable_(True)
        tv.setAutoresizingMask_(NSViewWidthSizable)
        container = tv.textContainer()
        if container is not None:
            container.setWidthTracksTextView_(True)
            container.setContainerSize_((self._panel_width - PAD * 2 - 12, 1e7))
        tv.setFont_(NSFont.systemFontOfSize_(13.0))
        tv.setTextColor_(NSColor.labelColor())
        tv.setTextContainerInset_((4.0, 4.0))
        scroll.setDocumentView_(tv)
        effect.addSubview_(scroll)
        self._scroll_view = scroll
        self._output_view = tv

        # Confirmation bar (hidden unless risk/untrusted guard triggers)
        self._confirm_label = self._make_label("", 11.5, NSColor.systemOrangeColor(), effect)
        self._confirm_yes_btn = self._make_btn("确认执行", "onConfirmTool:", effect)
        self._confirm_no_btn = self._make_btn("取消", "onCancelTool:", effect)

        # Footer action bar
        self._copy_btn = self._make_btn("复制", "onCopy:", effect)
        self._save_btn = self._make_btn("存笔记", "onSaveNote:", effect)
        self._speak_btn = self._make_btn("朗读", "onSpeak:", effect)
        self._new_btn = self._make_btn("新对话", "onNewSession:", effect)
        self._footer_label = self._make_label("", 11.0, NSColor.secondaryLabelColor(), effect)

        self._panel = panel
        self._effect_view = effect
        self._layout()

    def _make_btn(self, title: str, selector: str, parent) -> NSButton:
        btn = NSButton.alloc().initWithFrame_(NSMakeRect(0, 0, 64, 24))
        btn.setTitle_(title)
        btn.setBezelStyle_(NSBezelStyleRounded)
        btn.setFont_(NSFont.systemFontOfSize_(11.5))
        btn.setTarget_(self._delegate)
        btn.setAction_(selector)
        parent.addSubview_(btn)
        return btn

    def _make_label(self, text: str, font_size: float, color, parent) -> NSTextField:
        lbl = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 200, 18))
        lbl.setStringValue_(text)
        lbl.setBezeled_(False)
        lbl.setDrawsBackground_(False)
        lbl.setEditable_(False)
        lbl.setSelectable_(False)
        lbl.setFont_(NSFont.systemFontOfSize_(font_size))
        lbl.setTextColor_(color)
        parent.addSubview_(lbl)
        return lbl

    def has_marked_ime_text(self) -> bool:
        if self._input_field is None:
            return False
        try:
            editor = self._input_field.currentEditor()
            if editor is not None:
                return bool(editor.hasMarkedText())
        except Exception:
            pass
        return False

    def _should_expand(self) -> bool:
        return bool(
            self._transcript_entries
            or self._current_reply_buf
            or self._status_text
            or self._pending_confirm_tool
        )

    def on_window_resized(self) -> None:
        if self._programmatic_resize or self._panel is None:
            return
        frame = self._panel.frame()
        self._panel_width = max(MIN_PANEL_WIDTH, min(MAX_PANEL_WIDTH, float(frame.size.width)))
        if self._should_expand():
            self._user_expanded_height = max(200.0, min(MAX_PANEL_HEIGHT, float(frame.size.height)))
        self._layout(from_user_resize=True)
        self._panel.invalidateShadow()

    def _compute_height(self) -> float:
        if not self._should_expand():
            return COMPACT_HEIGHT
        if self._user_expanded_height is not None:
            return max(200.0, min(MAX_PANEL_HEIGHT, self._user_expanded_height))
        base = 152.0
        if self._pending_confirm_tool:
            base += 34.0
        rendered_len = sum(len(t) for _r, t in self._transcript_entries) + len(self._current_reply_buf)
        chars_per_line = max(36, int((self._panel_width - PAD * 2 - 20) / 12.0))
        extra_lines = max(3, min(20, rendered_len // chars_per_line + 2))
        return min(EXPANDED_MAX_HEIGHT, max(220.0, base + extra_lines * 19.0))

    def _layout(self, from_user_resize: bool = False) -> None:
        if self._panel is None or self._effect_view is None:
            return
        frame = self._panel.frame()
        if from_user_resize:
            w = max(MIN_PANEL_WIDTH, float(frame.size.width))
            height = max(COMPACT_HEIGHT, float(frame.size.height))
            self._panel_width = w
        else:
            w = self._panel_width
            height = self._compute_height()
            if abs(frame.size.height - height) > 1.0 or abs(frame.size.width - w) > 1.0:
                # Keep top edge anchored when programmatically expanding/collapsing.
                new_y = frame.origin.y + frame.size.height - height
                self._programmatic_resize = True
                try:
                    self._panel.setFrame_display_(NSMakeRect(frame.origin.x, new_y, w, height), True)
                finally:
                    self._programmatic_resize = False
                self._panel.invalidateShadow()
        self._effect_view.setFrame_(NSMakeRect(0, 0, w, height))

        top_y = height - 34.0
        # Top context strip
        x = PAD
        sel = self._context.active_selection()
        if sel:
            self._sel_chip_btn.setTitle_(f"已选 {len(sel)} 字 ×")
            self._sel_chip_btn.setFrame_(NSMakeRect(x, top_y, 118, 22))
            self._sel_chip_btn.setHidden_(False)
            x += 124
        else:
            self._sel_chip_btn.setHidden_(True)

        url = self._context.active_url()
        if url:
            dom = _short_domain(url)
            max_page_w = max(120.0, min(260.0, w - x - 120.0))
            self._page_chip_btn.setTitle_(f"网页: {dom[:24]} ×")
            self._page_chip_btn.setFrame_(NSMakeRect(x, top_y, max_page_w, 22))
            self._page_chip_btn.setHidden_(False)
            x += max_page_w + 6
        else:
            self._page_chip_btn.setHidden_(True)

        if not url and self._context.include_page and self._context.context_error:
            err_labels = {
                "automation_denied": "需授予浏览器自动化权限",
                "unsupported_browser": f"{self._context.app_name or '浏览器'}暂不支持读网址",
                "no_active_window": "无活动浏览器窗口",
                "timeout": "读网址超时",
            }
            self._err_label.setStringValue_(err_labels.get(self._context.context_error, self._context.context_error))
            self._err_label.setFrame_(NSMakeRect(x, top_y + 2, max(120.0, w - x - 116.0), 18))
            self._err_label.setHidden_(False)
        else:
            self._err_label.setHidden_(True)

        self._recapture_btn.setFrame_(NSMakeRect(w - PAD - 34, top_y, 34, 22))
        self._grab_sel_btn.setFrame_(NSMakeRect(w - PAD - 102, top_y, 64, 22))
        self._grab_sel_btn.setHidden_(bool(sel))

        # Input row
        input_y = top_y - 42.0
        self._send_btn.setTitle_("停止" if self._is_generating else "发送")
        self._voice_btn.setTitle_("停麦" if self._is_listening_voice else "语音")
        self._send_btn.setFrame_(NSMakeRect(w - PAD - 58, input_y + 2, 58, 28))
        self._voice_btn.setFrame_(NSMakeRect(w - PAD - 122, input_y + 2, 58, 28))
        self._input_field.setFrame_(NSMakeRect(PAD, input_y, max(180.0, w - PAD * 2 - 132), 32))

        # Status line
        status_y = input_y - 24.0
        self._status_label.setStringValue_(self._status_text)
        self._status_label.setFrame_(NSMakeRect(PAD, status_y, w - PAD * 2, 18))
        self._status_label.setHidden_(not bool(self._status_text))

        expanded = self._should_expand()
        self._scroll_view.setHidden_(not expanded)
        for btn in (self._copy_btn, self._save_btn, self._speak_btn, self._new_btn):
            btn.setHidden_(not expanded)
        self._footer_label.setHidden_(not expanded)

        confirm_h = 0.0
        if self._pending_confirm_tool:
            confirm_h = 34.0
            confirm_y = 42.0
            self._confirm_label.setStringValue_(self._pending_confirm_msg)
            self._confirm_label.setFrame_(NSMakeRect(PAD, confirm_y + 4, max(140.0, w - PAD * 2 - 150), 20))
            self._confirm_yes_btn.setFrame_(NSMakeRect(w - PAD - 142, confirm_y + 2, 76, 24))
            self._confirm_no_btn.setFrame_(NSMakeRect(w - PAD - 60, confirm_y + 2, 60, 24))
            self._confirm_label.setHidden_(False)
            self._confirm_yes_btn.setHidden_(False)
            self._confirm_no_btn.setHidden_(False)
        else:
            self._confirm_label.setHidden_(True)
            self._confirm_yes_btn.setHidden_(True)
            self._confirm_no_btn.setHidden_(True)

        if expanded:
            footer_y = 10.0
            self._copy_btn.setFrame_(NSMakeRect(PAD, footer_y, 56, 24))
            self._save_btn.setFrame_(NSMakeRect(PAD + 62, footer_y, 64, 24))
            self._speak_btn.setTitle_("停播" if self._is_speaking else "朗读")
            self._speak_btn.setFrame_(NSMakeRect(PAD + 132, footer_y, 56, 24))
            self._new_btn.setFrame_(NSMakeRect(PAD + 194, footer_y, 64, 24))
            self._footer_label.setFrame_(NSMakeRect(PAD + 266, footer_y + 3, max(100.0, w - PAD * 2 - 266), 18))

            scroll_w = w - PAD * 2
            scroll_bottom = 42.0 + confirm_h
            scroll_top = (status_y - 6.0) if self._status_text else (input_y - 8.0)
            scroll_h = max(48.0, scroll_top - scroll_bottom)
            self._scroll_view.setFrame_(NSMakeRect(PAD, scroll_bottom, scroll_w, scroll_h))
            if self._output_view is not None:
                inner_w = max(200.0, scroll_w - 14.0)
                tv_h = max(scroll_h, float(self._output_view.frame().size.height))
                self._output_view.setFrameSize_((inner_w, tv_h))
                container = self._output_view.textContainer()
                if container is not None:
                    container.setContainerSize_((inner_w, 1e7))

    def _render_output(self) -> None:
        if self._output_view is None:
            return
        attr = render_transcript_attributed(
            self._transcript_entries,
            streaming_reply=self._current_reply_buf,
        )
        storage = self._output_view.textStorage()
        if storage is not None:
            storage.setAttributedString_(attr)
        else:
            self._output_view.setString_(attr.string())
        length = attr.length()
        if length > 0:
            self._output_view.scrollRangeToVisible_((length, 0))

    def _position_on_active_screen(self) -> None:
        if self._panel is None:
            return
        scr = _screen_for_mouse()
        if scr is None:
            return
        vf = scr.visibleFrame()
        w = min(self._panel_width, float(vf.size.width) - 40.0)
        h = min(self._compute_height(), float(vf.size.height) - 60.0)
        self._panel_width = max(MIN_PANEL_WIDTH, w)
        x = vf.origin.x + (vf.size.width - self._panel_width) / 2.0
        y = max(vf.origin.y + 20.0, vf.origin.y + vf.size.height * 0.78 - h)
        self._programmatic_resize = True
        try:
            self._panel.setFrame_display_(NSMakeRect(x, y, self._panel_width, h), False)
        finally:
            self._programmatic_resize = False

    def toggle_panel(self) -> None:
        if self.is_visible:
            if self._panel is not None and not self._panel.isKeyWindow():
                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
                self._panel.makeKeyAndOrderFront_(None)
                self._panel.makeFirstResponder_(self._input_field)
                return
            self.hide_panel(restore_focus=True)
        else:
            self.show_panel()

    def show_panel(self) -> None:
        # Step 1: fast (<5ms) sync snapshot BEFORE stealing focus from previous app.
        snap, prev_app = capture_quick_context_sync()
        if prev_app is not None and int(prev_app.processIdentifier()) != os.getpid():
            self._prev_app = prev_app
        if (
            self._last_active_ts > 0
            and (time.monotonic() - self._last_active_ts) > SESSION_IDLE_RESET_SEC
        ):
            self.new_session(notify_daemon=True)

        self._context = snap
        self._build_ui()
        self._footer_label.setStringValue_("")
        self._layout()
        self._position_on_active_screen()

        self.is_visible = True
        if self._on_visibility_change is not None:
            self._on_visibility_change(True)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self._panel.invalidateShadow()
        self._panel.makeKeyAndOrderFront_(None)
        self._panel.makeFirstResponder_(self._input_field)

        # Step 2: enrich browser URL/title asynchronously using captured prev_app (never blocks summon).
        target_snap = snap
        def _bg_enrich() -> None:
            enrich_context_with_browser_async(target_snap)
            AppHelper.callAfter(self._on_context_enriched, target_snap)

        threading.Thread(target=_bg_enrich, daemon=True).start()

    def _on_context_enriched(self, snap: ContextSnapshot) -> None:
        if self._context is snap and self.is_visible:
            self._layout()

    def hide_panel(self, restore_focus: bool = True) -> None:
        """Hide panel WITHOUT cancelling background generation or clearing session."""
        if not self.is_visible:
            return
        daemon = self._get_daemon()
        if self._is_listening_voice and daemon is not None:
            daemon.stop_panel_voice_input()
        self.is_visible = False
        if self._panel is not None:
            self._panel.orderOut_(None)
        if self._on_visibility_change is not None:
            self._on_visibility_change(False)
        if restore_focus and self._prev_app is not None:
            try:
                self._prev_app.activateWithOptions_(0)
            except Exception:
                pass

    def remove_selection_chip(self) -> None:
        self._context.include_selection = False
        self._layout()

    def remove_page_chip(self) -> None:
        self._context.include_page = False
        self._layout()

    def recapture_context(self) -> None:
        if self._prev_app is None:
            self._footer_label.setStringValue_("无原应用引用")
            return
        prev = self._prev_app
        snap = ContextSnapshot(
            app_name=str(prev.localizedName() or "").strip(),
            bundle_id=str(prev.bundleIdentifier() or "").strip(),
            pid=int(prev.processIdentifier()),
            captured_at=time.time(),
        )
        self._context = snap
        self._layout()

        def _bg() -> None:
            enrich_context_with_browser_async(snap)
            AppHelper.callAfter(self._on_context_enriched, snap)

        threading.Thread(target=_bg, daemon=True).start()

    def grab_selection_fallback(self) -> None:
        """Explicit user-triggered Cmd+C fallback for apps where AX doesn't expose selection."""
        if self._prev_app is None:
            self._footer_label.setStringValue_("无原应用可读取")
            return
        self._grab_seq += 1
        seq = self._grab_seq
        self._status_text = "正在读取原应用选区…"
        self._layout()
        prev = self._prev_app

        def _bg() -> None:
            try:
                prev.activateWithOptions_(0)
            except Exception:
                pass
            time.sleep(0.20)
            ctx, reason = read_selection_with_context(allow_clipboard_fallback=True)
            AppHelper.callAfter(self._finish_grab_selection, seq, ctx, reason)

        threading.Thread(target=_bg, daemon=True).start()

    def _finish_grab_selection(self, seq: int, ctx: dict[str, str] | None, reason: str) -> None:
        if seq != self._grab_seq:
            return
        self._status_text = ""
        if ctx and ctx.get("text"):
            self._context.selected_text = ctx["text"]
            self._context.selection_source = ctx.get("selection_source", "clipboard")
            self._context.include_selection = True
            self._footer_label.setStringValue_(f"已抓取 {len(ctx['text'])} 字")
        else:
            self._footer_label.setStringValue_(
                "未检测到选中文字" if reason == "empty_selection" else f"抓取失败：{reason}"
            )
        # Never force-pop the panel back open if the user dismissed it with Esc mid-grab.
        if self.is_visible and self._panel is not None:
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self._panel.makeKeyAndOrderFront_(None)
            self._panel.makeFirstResponder_(self._input_field)
        self._layout()

    def handle_send_or_stop(self) -> None:
        if self._is_generating:
            self.cancel_active_task()
        else:
            self.submit_input()

    def cancel_active_task(self) -> None:
        daemon = self._get_daemon()
        if daemon is not None:
            daemon.cancel_panel_turn()
        self._is_generating = False
        self._is_speaking = False
        self._status_text = "已停止"
        self._layout()

    def submit_input(self) -> None:
        if self._input_field is None:
            return
        text = str(self._input_field.stringValue() or "").strip()
        if not text:
            return
        daemon = self._get_daemon()
        if daemon is None:
            self._status_text = "后台尚未就绪"
            self._layout()
            return
        self._input_field.setStringValue_("")
        used_voice = self._last_input_was_voice
        self._last_input_was_voice = False
        self._active_request_id += 1
        req_id = self._active_request_id
        self._pending_confirm_tool = ""
        self._pending_confirm_msg = ""
        self._confirm_created_at = 0.0
        self._transcript_entries.append(("user", text))
        self._current_reply_buf = ""
        self._is_generating = True
        self._last_active_ts = time.monotonic()
        self._status_text = "思考中…"
        self._footer_label.setStringValue_("")
        self._render_output()
        self._layout()

        req = TurnRequest(
            text=text,
            input_mode="voice" if used_voice else "text",
            output_mode="text",
            invocation_source="panel_voice" if used_voice else "hotkey_panel",
            context_snapshot=self._context,
            session_id="panel",
            request_id=str(req_id),
        )
        cb = TurnCallbacks(
            on_delta=lambda chunk, rid=req_id: AppHelper.callAfter(self._on_delta, rid, chunk),
            on_status=lambda st, rid=req_id: AppHelper.callAfter(self._on_status, rid, st),
            on_confirmation_needed=lambda t, m, rid=req_id: AppHelper.callAfter(self._on_confirm_needed, rid, t, m),
            on_complete=lambda full, intr, rid=req_id: AppHelper.callAfter(self._on_complete, rid, full, intr),
            on_error=lambda err, rid=req_id: AppHelper.callAfter(self._on_status, rid, err),
        )
        daemon.submit_turn(req, cb)

    def _on_delta(self, req_id: int, chunk: str) -> None:
        if req_id != self._active_request_id:
            return
        self._current_reply_buf += chunk
        self._render_output()
        self._layout()

    def _on_status(self, req_id: int, status: str) -> None:
        if req_id != 0 and req_id != self._active_request_id:
            return
        self._status_text = status
        self._layout()

    def _on_confirm_needed(self, req_id: int, tool_name: str, msg: str) -> None:
        if req_id != self._active_request_id:
            return
        self._pending_confirm_tool = tool_name
        self._pending_confirm_msg = msg
        self._confirm_created_at = time.monotonic()
        self._layout()

    def _on_complete(self, req_id: int, full_text: str, interrupted: bool) -> None:
        if req_id != self._active_request_id:
            return
        self._is_generating = False
        reply = self._current_reply_buf or full_text
        self._current_reply_buf = ""
        if reply:
            self._transcript_entries.append(("assistant", reply + ("（已中断）" if interrupted else "")))
            self._last_reply = reply
        self._status_text = "已中断" if interrupted else ""
        self._last_active_ts = time.monotonic()
        self._render_output()
        self._layout()

    def respond_confirmation(self, confirm: bool) -> None:
        if self._confirm_created_at > 0 and (time.monotonic() - self._confirm_created_at) > 45.0:
            self._pending_confirm_tool = ""
            self._pending_confirm_msg = ""
            self._confirm_created_at = 0.0
            self._status_text = "确认已超时，请重新发起请求"
            self._layout()
            return
        self._pending_confirm_tool = ""
        self._pending_confirm_msg = ""
        self._confirm_created_at = 0.0
        if self._input_field is not None:
            self._input_field.setStringValue_("确认执行" if confirm else "取消")
        self.submit_input()

    def toggle_voice_input(self) -> None:
        daemon = self._get_daemon()
        if daemon is None:
            return
        if self._is_listening_voice:
            daemon.stop_panel_voice_input()
            return
        self._is_listening_voice = True
        self._status_text = "正在听你说…（说完填入输入框）"
        self._layout()
        daemon.start_panel_voice_input(
            on_transcript=lambda txt: AppHelper.callAfter(self._on_voice_transcript, txt),
            on_status=lambda st: AppHelper.callAfter(self._on_status, 0, st),
            on_done=lambda: AppHelper.callAfter(self._on_voice_done),
        )

    def _on_voice_transcript(self, text: str) -> None:
        if self._input_field is None:
            return
        self._last_input_was_voice = True
        existing = str(self._input_field.stringValue() or "").strip()
        self._input_field.setStringValue_(f"{existing} {text}".strip() if existing else text)
        self._panel.makeFirstResponder_(self._input_field)

    def _on_voice_done(self) -> None:
        self._is_listening_voice = False
        self._layout()

    def copy_last_reply(self) -> None:
        if not self._last_reply:
            return
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(self._last_reply, NSPasteboardTypeString)
        self._footer_label.setStringValue_("已复制回答")

    def save_last_reply_to_note(self) -> None:
        daemon = self._get_daemon()
        if daemon is None or not self._last_reply:
            return
        content = self._last_reply
        snap = self._context

        def _bg() -> None:
            from .app import _turn_audio_ctx
            prev_silent = getattr(_turn_audio_ctx, "silent", False)
            _turn_audio_ctx.silent = True
            try:
                res = daemon._tool_save_note_rich(
                    {
                        "content": content,
                        "source_title": snap.active_page_title(),
                        "source_url": snap.active_url(),
                        "source_app": snap.app_name,
                    }
                )
            finally:
                _turn_audio_ctx.silent = prev_silent
            msg = f"已存：{res.get('path') or res.get('file')}" if res.get("ok") else f"保存失败：{res.get('error')}"
            AppHelper.callAfter(lambda: self._footer_label.setStringValue_(msg))

        threading.Thread(target=_bg, daemon=True).start()

    def toggle_speak_last_reply(self) -> None:
        daemon = self._get_daemon()
        if daemon is None or not self._last_reply:
            return
        if self._is_speaking:
            daemon.stop_on_demand_speech()
            self._is_speaking = False
            self._layout()
            return
        self._is_speaking = True
        self._layout()
        daemon.speak_text_on_demand(
            self._last_reply,
            on_done=lambda: AppHelper.callAfter(self._on_speak_done),
        )

    def _on_speak_done(self) -> None:
        self._is_speaking = False
        self._layout()

    def new_session(self, notify_daemon: bool = True) -> None:
        self._transcript_entries.clear()
        self._current_reply_buf = ""
        self._last_reply = ""
        self._pending_confirm_tool = ""
        self._pending_confirm_msg = ""
        self._confirm_created_at = 0.0
        self._active_request_id = 0
        self._grab_seq = 0
        self._status_text = ""
        self._last_active_ts = 0.0
        self._last_input_was_voice = False
        self._user_expanded_height = None
        if notify_daemon:
            daemon = self._get_daemon()
            if daemon is not None:
                daemon.clear_panel_session()
        if self._output_view is not None:
            self._render_output()
            self._footer_label.setStringValue_("已开启新对话")
            self._layout()
