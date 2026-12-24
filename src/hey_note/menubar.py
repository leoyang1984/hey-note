"""Native macOS top menu bar resident app for hey-note."""

from __future__ import annotations

import signal
import threading

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSOffState,
    NSObject,
    NSOnState,
    NSStatusBar,
    NSVariableStatusItemLength,
)
from PyObjCTools import AppHelper

from .app import (
    HeyNoteDaemon,
    STATE_DICTATING,
    STATE_IDLE,
    STATE_LISTENING,
    STATE_MUTED,
    STATE_SPEAKING,
    STATE_THINKING,
)
from .config import Settings
from .input_injector import is_accessibility_trusted, open_accessibility_settings

STATE_SYMBOLS = {
    STATE_IDLE: "waveform",
    STATE_LISTENING: "waveform.circle.fill",
    STATE_DICTATING: "keyboard.fill",
    STATE_THINKING: "ellipsis.circle",
    STATE_SPEAKING: "speaker.wave.2.fill",
    STATE_MUTED: "mic.slash",
}


def make_symbol_image(symbol_name: str, fallback: str = "waveform") -> NSImage | None:
    img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol_name, "Hey Note")
    if img is None and fallback:
        img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(fallback, "Hey Note")
    if img is not None:
        img.setTemplate_(True)
    return img


class HeyNoteMenuBarController(NSObject):
    def initWithSettings_(self, settings: Settings):
        self = objc.super(HeyNoteMenuBarController, self).init()
        if self is None:
            return None
        self.settings = settings
        self.daemon: HeyNoteDaemon | None = None
        self.daemon_thread: threading.Thread | None = None

        self.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength
        )
        btn = self.status_item.button()
        if btn is not None:
            img = make_symbol_image(STATE_SYMBOLS[STATE_IDLE])
            if img is not None:
                btn.setImage_(img)
            else:
                btn.setTitle_("HN")
            btn.setToolTip_("Hey Note")

        self.menu = NSMenu.alloc().init()
        self.menu.setDelegate_(self)

        self.state_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "状态：正在启动…", None, ""
        )
        self.state_item.setEnabled_(False)
        self.menu.addItem_(self.state_item)

        self.activity_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "最近：初始化本地模型", None, ""
        )
        self.activity_item.setEnabled_(False)
        self.menu.addItem_(self.activity_item)

        self.menu.addItem_(NSMenuItem.separatorItem())

        self.wake_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "立即唤醒聆听", "onWake:", ""
        )
        self.wake_item.setTarget_(self)
        self.menu.addItem_(self.wake_item)

        self.dictate_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "语音输入到当前输入框", "onDictate:", ""
        )
        self.dictate_item.setTarget_(self)
        self.menu.addItem_(self.dictate_item)

        self.interrupt_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "打断当前播报", "onInterrupt:", ""
        )
        self.interrupt_item.setTarget_(self)
        self.menu.addItem_(self.interrupt_item)

        self.mute_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "暂停语音唤醒", "onToggleMute:", ""
        )
        self.mute_item.setTarget_(self)
        self.menu.addItem_(self.mute_item)

        self.menu.addItem_(NSMenuItem.separatorItem())

        # Quick open apps submenu
        apps_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("快捷打开", None, "")
        apps_menu = NSMenu.alloc().init()
        for app_name in self.settings.app_aliases.keys():
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                app_name, "onOpenApp:", ""
            )
            item.setTarget_(self)
            item.setRepresentedObject_(app_name)
            apps_menu.addItem_(item)
        apps_root.setSubmenu_(apps_menu)
        self.menu.addItem_(apps_root)

        self.send_return_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "发送键：回车 (Return)", "onSelectReturn:", ""
        )
        self.send_return_item.setTarget_(self)
        self.send_return_item.setState_(NSOnState)
        self.menu.addItem_(self.send_return_item)

        self.send_cmd_return_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "发送键：⌘ + 回车", "onSelectCmdReturn:", ""
        )
        self.send_cmd_return_item.setTarget_(self)
        self.send_cmd_return_item.setState_(NSOffState)
        self.menu.addItem_(self.send_cmd_return_item)

        self.ax_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "辅助功能权限：检测中…", "onOpenAccessibility:", ""
        )
        self.ax_item.setTarget_(self)
        self.menu.addItem_(self.ax_item)

        self.clear_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "清空对话记忆", "onClearMemory:", ""
        )
        self.clear_item.setTarget_(self)
        self.menu.addItem_(self.clear_item)

        self.menu.addItem_(NSMenuItem.separatorItem())

        self.quit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "退出 Hey Note", "onQuit:", "q"
        )
        self.quit_item.setTarget_(self)
        self.menu.addItem_(self.quit_item)

        self.status_item.setMenu_(self.menu)
        self._refresh_accessibility_item()
        return self

    def startDaemon(self) -> None:
        def _runner() -> None:
            try:
                daemon = HeyNoteDaemon(
                    self.settings,
                    on_state_change=lambda st, lbl: AppHelper.callAfter(
                        self._update_state_ui, st, lbl
                    ),
                    on_activity=lambda txt: AppHelper.callAfter(
                        self._update_activity_ui, txt
                    ),
                )
                self.daemon = daemon
                daemon.run(enable_stdin=False)
            except Exception as exc:
                print(f"[MenuBar Error] {exc}")
                AppHelper.callAfter(self._update_state_ui, STATE_MUTED, f"启动失败: {exc}")

        self.daemon_thread = threading.Thread(target=_runner, daemon=True)
        self.daemon_thread.start()

    def _update_state_ui(self, state: str, label: str) -> None:
        symbol = STATE_SYMBOLS.get(state, "waveform")
        btn = self.status_item.button()
        if btn is not None:
            img = make_symbol_image(symbol)
            if img is not None:
                btn.setImage_(img)
            btn.setToolTip_(f"Hey Note - {label}")
        self.state_item.setTitle_(f"状态：{label}")
        self.mute_item.setState_(NSOnState if state == STATE_MUTED else NSOffState)

    def _update_activity_ui(self, text: str) -> None:
        self.activity_item.setTitle_(f"最近：{text}")

    def _refresh_accessibility_item(self) -> None:
        trusted = is_accessibility_trusted()
        if trusted:
            self.ax_item.setTitle_("辅助功能权限：已授权 ✓")
        else:
            self.ax_item.setTitle_("辅助功能权限：未授权（点此开启）")

    # NSMenuDelegate
    def menuWillOpen_(self, menu) -> None:
        self._refresh_accessibility_item()

    # Menu actions
    def onWake_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_wake_manual, daemon=True).start()

    def onDictate_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_dictate_manual, daemon=True).start()

    def onInterrupt_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_interrupt_manual, daemon=True).start()

    def onToggleMute_(self, sender) -> None:
        if self.daemon is None:
            return
        new_muted = not self.daemon.muted
        self.daemon.set_muted(new_muted)
        self.mute_item.setState_(NSOnState if new_muted else NSOffState)

    def onOpenApp_(self, sender) -> None:
        app_name = sender.representedObject()
        if app_name and self.daemon is not None:
            threading.Thread(
                target=self.daemon.trigger_open_app, args=(str(app_name),), daemon=True
            ).start()

    def onSelectReturn_(self, sender) -> None:
        self.send_return_item.setState_(NSOnState)
        self.send_cmd_return_item.setState_(NSOffState)
        if self.daemon is not None:
            self.daemon.set_use_cmd_enter(False)

    def onSelectCmdReturn_(self, sender) -> None:
        self.send_return_item.setState_(NSOffState)
        self.send_cmd_return_item.setState_(NSOnState)
        if self.daemon is not None:
            self.daemon.set_use_cmd_enter(True)

    def onOpenAccessibility_(self, sender) -> None:
        open_accessibility_settings(prompt=not is_accessibility_trusted())

    def onClearMemory_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_clear_memory, daemon=True).start()

    def onQuit_(self, sender) -> None:
        if self.daemon is not None:
            self.daemon.stop()
        NSApplication.sharedApplication().terminate_(None)


def main() -> None:
    settings = Settings.from_env()
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    controller = HeyNoteMenuBarController.alloc().initWithSettings_(settings)
    controller.startDaemon()

    def _handle_sigint(signum, frame) -> None:
        if controller.daemon is not None:
            controller.daemon.stop()
        AppHelper.callAfter(app.terminate_, None)

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
