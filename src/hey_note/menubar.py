"""Native macOS top menu bar resident app for hey-note."""

from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import threading
import traceback

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSImage,
    NSImageSymbolConfiguration,
    NSMenu,
    NSMenuItem,
    NSSavePanel,
    NSModalResponseOK,
    NSOffState,
    NSObject,
    NSOnState,
    NSStatusBar,
    NSVariableStatusItemLength,
)
from Foundation import NSTimer
from PyObjCTools import AppHelper

from .app import (
    HeyNoteDaemon,
    STATE_DICTATING,
    STATE_IDLE,
    STATE_LISTENING,
    STATE_MUTED,
    STATE_NOTE_CAPTURING,
    STATE_PANEL_LISTENING,
    STATE_SPEAKING,
    STATE_THINKING,
)
from .autostart import disable_autostart, enable_autostart, is_autostart_enabled
from .commands import resolve_commands_path
from .config import PROJECT_ROOT, Settings, discover_voice_options
from .hotkeys import GlobalHotkeyManager, format_hotkey_label
from .hud import FloatingCapsuleHUD
from .input_injector import is_accessibility_trusted, open_accessibility_settings
from .memory import resolve_memory_path
from .obsidian_note import resolve_note_path
from .quick_panel import QuickTextPanelController
from .reminders import format_reminder_time

STATE_SYMBOLS = {
    STATE_IDLE: "waveform",
    STATE_LISTENING: "waveform.circle.fill",
    STATE_DICTATING: "keyboard.fill",
    STATE_NOTE_CAPTURING: "square.and.pencil",
    STATE_PANEL_LISTENING: "mic.fill",
    STATE_THINKING: "ellipsis.circle",
    STATE_SPEAKING: "speaker.wave.2.fill",
    STATE_MUTED: "mic.slash",
}


def make_symbol_image(symbol_name: str, fallback: str = "waveform") -> NSImage | None:
    img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol_name, "Hey Note")
    if img is None and fallback:
        img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(fallback, "Hey Note")
    if img is not None:
        cfg = NSImageSymbolConfiguration.configurationWithPointSize_weight_(15.0, 0.23)
        if cfg is not None:
            styled = img.imageWithSymbolConfiguration_(cfg)
            if styled is not None:
                img = styled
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
        self.app_bundle_path = PROJECT_ROOT / "HeyNote.app"
        self.hud: FloatingCapsuleHUD | None = None
        self.quick_panel: QuickTextPanelController | None = None
        self.hotkeys: GlobalHotkeyManager | None = None
        self.status_item = None
        self.menu = None
        self._hotkey_retry_timer: NSTimer | None = None
        self._launched = False
        return self

    def ensureLaunched(self) -> None:
        if self._launched:
            return
        self.setupUI()
        self.startDaemon()
        NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            0.6,
            False,
            lambda _t: self._log_status_item_state(),
        )
        NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            2.5,
            False,
            lambda _t: self._log_status_item_state(),
        )

    def applicationDidFinishLaunching_(self, notification) -> None:
        self.ensureLaunched()

    def _log_status_item_state(self) -> None:
        if self.status_item is None:
            print("[MenuBar] status_item is None")
            return
        btn = self.status_item.button()
        win = btn.window() if btn is not None else None
        frame = win.frame() if win is not None else None
        print(
            f"[MenuBar] status_item visible={self.status_item.isVisible()} "
            f"frame={frame} btn_title={btn.title() if btn is not None else None!r}"
        )

    def setupUI(self) -> None:
        if self._launched:
            return
        self._launched = True

        self.hud = FloatingCapsuleHUD()
        self.quick_panel = QuickTextPanelController(
            get_daemon=lambda: self.daemon,
            on_visibility_change=self._on_quick_panel_visibility,
        )
        self.hotkeys = GlobalHotkeyManager(
            on_wake_toggle=lambda: AppHelper.callAfter(self._handle_hotkey_wake),
            on_dictate=lambda: AppHelper.callAfter(self._handle_hotkey_dictate),
            on_quick_panel=lambda: AppHelper.callAfter(self._handle_hotkey_panel),
            panel_hotkey=self.settings.panel_hotkey,
        )
        if not self.hotkeys.start():
            self._schedule_hotkey_retry()

        self.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength
        )
        self.status_item.setAutosaveName_("HeyNoteStatusItem")
        self.status_item.setVisible_(True)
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
        if self.settings.light_entity_id:
            label = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "露西 · 灯光开发版 fix8", None, ""
            )
            label.setEnabled_(False)
            self.menu.addItem_(label)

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
            "立即唤醒聆听（⌥ Space）", "onWake:", ""
        )
        self.wake_item.setTarget_(self)
        self.menu.addItem_(self.wake_item)

        panel_lbl = format_hotkey_label(self.settings.panel_hotkey)
        self.panel_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            f"快速文字对话（{panel_lbl}）", "onQuickPanel:", ""
        )
        self.panel_item.setTarget_(self)
        self.menu.addItem_(self.panel_item)

        self.dictate_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "语音输入到当前输入框（⌥ D）", "onDictate:", ""
        )
        self.dictate_item.setTarget_(self)
        self.menu.addItem_(self.dictate_item)

        self.quick_note_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "语音速记到 Obsidian", "onQuickNote:", ""
        )
        self.quick_note_item.setTarget_(self)
        self.menu.addItem_(self.quick_note_item)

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

        self.hud_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "显示悬浮小胶囊", "onToggleHUD:", ""
        )
        self.hud_item.setTarget_(self)
        self.hud_item.setState_(NSOnState)
        self.menu.addItem_(self.hud_item)

        self.barge_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "免唤醒直插话（硬件 AEC）", "onToggleBargeIn:", ""
        )
        self.barge_item.setTarget_(self)
        self.barge_item.setState_(NSOnState)
        self.menu.addItem_(self.barge_item)

        self.polish_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "语音输入自动润色（DeepSeek）", "onTogglePolish:", ""
        )
        self.polish_item.setTarget_(self)
        self.polish_item.setState_(
            NSOnState if self.settings.dictation_polish_enabled else NSOffState
        )
        self.menu.addItem_(self.polish_item)

        self.ready_tone_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "开麦提示音", "onToggleReadyTone:", ""
        )
        self.ready_tone_item.setTarget_(self)
        self.ready_tone_item.setState_(
            NSOnState if self.settings.ready_tone_enabled else NSOffState
        )
        self.menu.addItem_(self.ready_tone_item)

        perf_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("逐轮性能监测", None, "")
        perf_menu = NSMenu.alloc().init()
        perf_menu.setAutoenablesItems_(False)
        self.perf_toggle = perf_menu.addItemWithTitle_action_keyEquivalent_(
            "启用监测（本次运行）", "onTogglePerformance:", ""
        )
        self.perf_toggle.setTarget_(self)
        self.perf_count = perf_menu.addItemWithTitle_action_keyEquivalent_("已记录 0 轮", None, "")
        self.perf_count.setEnabled_(False)
        self.perf_export = perf_menu.addItemWithTitle_action_keyEquivalent_(
            "导出脱敏报告…", "onExportPerformance:", ""
        )
        self.perf_export.setTarget_(self)
        self.perf_hint = perf_menu.addItemWithTitle_action_keyEquivalent_(
            "关闭后清空记录，请先导出", None, ""
        )
        self.perf_hint.setEnabled_(False)
        perf_root.setSubmenu_(perf_menu)
        self.menu.addItem_(perf_root)

        voice_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("切换音色", None, "")
        self.voice_menu = NSMenu.alloc().init()
        self._voice_menu_state: tuple[tuple[tuple[str, str], ...], str] = ((), "")
        self._rebuild_voice_menu(self.settings.doubao_voice)
        voice_root.setSubmenu_(self.voice_menu)
        self.menu.addItem_(voice_root)

        self.reminders_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "待触发提醒（0）", None, ""
        )
        self.reminders_menu = NSMenu.alloc().init()
        self.reminders_root.setSubmenu_(self.reminders_menu)
        self.menu.addItem_(self.reminders_root)
        self._rebuild_reminders_menu()

        self.autostart_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "开机自动启动", "onToggleAutostart:", ""
        )
        self.autostart_item.setTarget_(self)
        self.menu.addItem_(self.autostart_item)

        self.hotkey_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "快捷键状态：检测中…", "onOpenAccessibility:", ""
        )
        self.hotkey_item.setTarget_(self)
        self.menu.addItem_(self.hotkey_item)

        apps_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("快捷打开", None, "")
        self.apps_menu = NSMenu.alloc().init()
        self._apps_menu_names: tuple[str, ...] = ()
        self._rebuild_apps_menu(tuple(self.settings.app_aliases.keys()))
        apps_root.setSubmenu_(self.apps_menu)
        self.menu.addItem_(apps_root)

        self.open_inbox_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "打开速记文件", "onOpenInbox:", ""
        )
        self.open_inbox_item.setTarget_(self)
        self.menu.addItem_(self.open_inbox_item)

        self.edit_commands_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "编辑指令表（commands.yaml）", "onEditCommands:", ""
        )
        self.edit_commands_item.setTarget_(self)
        self.menu.addItem_(self.edit_commands_item)

        self.edit_memory_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "编辑个人记忆（memory.md）", "onEditMemory:", ""
        )
        self.edit_memory_item.setTarget_(self)
        self.menu.addItem_(self.edit_memory_item)

        self.reload_tools_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "重载配置（指令表 / 工具 / 记忆）", "onReloadTools:", ""
        )
        self.reload_tools_item.setTarget_(self)
        self.menu.addItem_(self.reload_tools_item)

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
        self._refresh_system_items()

    def _schedule_hotkey_retry(self) -> None:
        if self._hotkey_retry_timer is not None:
            return
        self._hotkey_retry_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            3.0,
            True,
            lambda _t: self._try_activate_hotkeys(),
        )

    def _try_activate_hotkeys(self) -> None:
        if self.hotkeys is None:
            return
        if self.hotkeys.active:
            if self._hotkey_retry_timer is not None:
                self._hotkey_retry_timer.invalidate()
                self._hotkey_retry_timer = None
            return
        if is_accessibility_trusted() and self.hotkeys.ensure_started():
            if self._hotkey_retry_timer is not None:
                self._hotkey_retry_timer.invalidate()
                self._hotkey_retry_timer = None
            self._refresh_system_items()
            if self.hud is not None:
                self.hud.show_toast("全局快捷键已启用")

    def _handle_hotkey_wake(self) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_wake_toggle, daemon=True).start()

    def _handle_hotkey_dictate(self) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_dictate_manual, daemon=True).start()

    def _handle_hotkey_panel(self) -> None:
        if self.quick_panel is not None:
            self.quick_panel.toggle_panel()

    def _on_quick_panel_visibility(self, visible: bool) -> None:
        if visible and self.hud is not None:
            self.hud.hide(force=True)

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
                    on_toast=lambda txt: AppHelper.callAfter(
                        self._show_toast_ui, txt
                    ),
                )
                self.daemon = daemon
                daemon.run(enable_stdin=False)
            except Exception as exc:
                print(f"[MenuBar Error] {exc}\n{traceback.format_exc()}", flush=True)
                AppHelper.callAfter(self._update_state_ui, STATE_MUTED, f"启动失败: {exc}")

        self.daemon_thread = threading.Thread(target=_runner, daemon=True)
        self.daemon_thread.start()

    def _update_state_ui(self, state: str, label: str) -> None:
        if self.status_item is None:
            return
        symbol = STATE_SYMBOLS.get(state, "waveform")
        btn = self.status_item.button()
        if btn is not None:
            img = make_symbol_image(symbol)
            if img is not None:
                btn.setImage_(img)
            btn.setToolTip_(f"Hey Note - {label}")
        self.state_item.setTitle_(f"状态：{label}")
        self.mute_item.setState_(NSOnState if state == STATE_MUTED else NSOffState)
        if self.hud is not None:
            if (self.quick_panel is not None and self.quick_panel.is_visible) or state in (STATE_IDLE, STATE_MUTED):
                self.hud.hide()
            else:
                self.hud.show_state(state, label)

    def _update_activity_ui(self, text: str) -> None:
        if self.status_item is not None:
            self.activity_item.setTitle_(f"最近：{text}")

    def _show_toast_ui(self, text: str) -> None:
        if self.hud is not None:
            self.hud.show_toast(text)

    def _rebuild_apps_menu(self, app_names: tuple[str, ...]) -> None:
        if app_names == self._apps_menu_names:
            return
        self.apps_menu.removeAllItems()
        for app_name in app_names:
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                app_name, "onOpenApp:", ""
            )
            item.setTarget_(self)
            item.setRepresentedObject_(app_name)
            self.apps_menu.addItem_(item)
        self._apps_menu_names = app_names

    def _rebuild_voice_menu(self, active_voice: str) -> None:
        options = tuple(discover_voice_options(active_voice, PROJECT_ROOT))
        new_state = (options, active_voice)
        if new_state == self._voice_menu_state:
            return
        self.voice_menu.removeAllItems()
        for label, voice_id in options:
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                label, "onSelectVoice:", ""
            )
            item.setTarget_(self)
            item.setState_(NSOnState if voice_id == active_voice else NSOffState)
            item.setRepresentedObject_((voice_id, label))
            self.voice_menu.addItem_(item)
        self._voice_menu_state = new_state

    def _rebuild_reminders_menu(self) -> None:
        items = self.daemon.reminders.list_active() if self.daemon is not None else []
        self.reminders_root.setTitle_(f"待触发提醒（{len(items)}）")
        self.reminders_menu.removeAllItems()
        if not items:
            empty = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "暂无待触发提醒", None, ""
            )
            empty.setEnabled_(False)
            self.reminders_menu.addItem_(empty)
            return
        for rem in items:
            title = f"{format_reminder_time(rem.due_ts)} · {rem.title}（点此取消）"
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                title, "onCancelReminder:", ""
            )
            mi.setTarget_(self)
            mi.setRepresentedObject_(rem.id)
            self.reminders_menu.addItem_(mi)

    def _refresh_system_items(self) -> None:
        if self.status_item is None:
            return
        self._rebuild_reminders_menu()
        self._refresh_performance()
        if self.daemon is not None:
            self._rebuild_apps_menu(tuple(self.daemon.command_table.apps.keys()))
            self._rebuild_voice_menu(self.daemon.current_voice)
        else:
            self._rebuild_voice_menu(self.settings.doubao_voice)
        trusted = is_accessibility_trusted()
        if trusted:
            if self.hotkeys is not None:
                self.hotkeys.ensure_started()
            self.ax_item.setTitle_("辅助功能权限：已授权 ✓")
        else:
            self.ax_item.setTitle_("辅助功能权限：未授权（点此开启）")

        if self.hotkeys is not None and self.hotkeys.active:
            panel_lbl = format_hotkey_label(self.settings.panel_hotkey)
            self.hotkey_item.setTitle_(f"快捷键：⌥ Space / ⌥ D / {panel_lbl} 已启用 ✓")
            self.hotkey_item.setEnabled_(False)
        else:
            self.hotkey_item.setTitle_("快捷键：需开启辅助功能权限")
            self.hotkey_item.setEnabled_(True)

        enabled = is_autostart_enabled()
        self.autostart_item.setState_(NSOnState if enabled else NSOffState)

        if self.daemon is not None:
            self.polish_item.setState_(
                NSOnState if self.daemon.dictation_polish_enabled else NSOffState
            )
            self.ready_tone_item.setState_(
                NSOnState if self.daemon.ready_tone_enabled else NSOffState
            )
        else:
            self.polish_item.setState_(
                NSOnState if self.settings.dictation_polish_enabled else NSOffState
            )
            self.ready_tone_item.setState_(
                NSOnState if self.settings.ready_tone_enabled else NSOffState
            )

        if self.daemon is not None and self.daemon.aec_active:
            self.barge_item.setTitle_("免唤醒直插话（硬件 AEC ✓）")
            self.barge_item.setEnabled_(True)
            self.barge_item.setState_(
                NSOnState if self.daemon.direct_barge_in_enabled else NSOffState
            )
        else:
            self.barge_item.setTitle_("免唤醒直插话（等待 AEC）")
            self.barge_item.setEnabled_(True)
            self.barge_item.setState_(NSOffState)

    # NSMenuDelegate
    def menuWillOpen_(self, menu) -> None:
        self._refresh_system_items()

    # Menu actions
    def onWake_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_wake_manual, daemon=True).start()

    def onQuickPanel_(self, sender) -> None:
        if self.quick_panel is not None:
            self.quick_panel.toggle_panel()

    def onDictate_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_dictate_manual, daemon=True).start()

    def onQuickNote_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_quick_note_manual, daemon=True).start()

    def onInterrupt_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.trigger_interrupt_manual, daemon=True).start()

    def onToggleMute_(self, sender) -> None:
        if self.daemon is None:
            return
        new_muted = not self.daemon.muted
        self.daemon.set_muted(new_muted)
        self.mute_item.setState_(NSOnState if new_muted else NSOffState)

    def onToggleHUD_(self, sender) -> None:
        if self.hud is None:
            return
        new_enabled = not self.hud.enabled
        self.hud.set_enabled(new_enabled)
        self.hud_item.setState_(NSOnState if new_enabled else NSOffState)

    def onToggleBargeIn_(self, sender) -> None:
        if self.daemon is None:
            return
        new_enabled = not self.daemon.direct_barge_in_enabled
        self.daemon.set_direct_barge_in(new_enabled)
        self.barge_item.setState_(NSOnState if new_enabled else NSOffState)

    def onTogglePolish_(self, sender) -> None:
        if self.daemon is None:
            return
        new_enabled = not self.daemon.dictation_polish_enabled
        self.daemon.set_dictation_polish(new_enabled)
        self.polish_item.setState_(NSOnState if new_enabled else NSOffState)

    def onToggleReadyTone_(self, sender) -> None:
        if self.daemon is None:
            return
        new_enabled = not self.daemon.ready_tone_enabled
        self.daemon.set_ready_tone(new_enabled)
        self.ready_tone_item.setState_(NSOnState if new_enabled else NSOffState)

    @objc.python_method
    def _refresh_performance(self):
        monitor = self.daemon.performance if self.daemon else None
        enabled = bool(monitor and monitor.enabled)
        self.perf_toggle.setEnabled_(monitor is not None)
        self.perf_toggle.setState_(NSOnState if enabled else NSOffState)
        count = monitor.count if enabled else 0
        self.perf_count.setTitle_(f"已记录 {count} 轮（最近 200 轮）")
        self.perf_export.setEnabled_(enabled and count > 0)

    def onTogglePerformance_(self, sender) -> None:
        if self.daemon is not None:
            monitor = self.daemon.performance
            monitor.enable(not monitor.enabled)
            self._refresh_performance()

    def onExportPerformance_(self, sender) -> None:
        if self.daemon is None or not self.daemon.performance.enabled:
            return
        panel = NSSavePanel.savePanel()
        panel.setNameFieldStringValue_("HeyNote-performance.json")
        if panel.runModal() != NSModalResponseOK:
            return
        try:
            report = self.daemon.performance.snapshot()
            Path(panel.URL().path()).write_text(json.dumps(report, indent=2), encoding="utf-8")
            self._show_toast_ui("已导出脱敏性能报告")
        except OSError:
            self._show_toast_ui("无法保存性能报告，请更换目录")

    def onSelectVoice_(self, sender) -> None:
        payload = sender.representedObject()
        if not payload or self.daemon is None:
            return
        voice_id, label = str(payload[0]), str(payload[1])
        threading.Thread(
            target=self.daemon.set_voice,
            args=(voice_id, label, True),
            daemon=True,
        ).start()

    def onCancelReminder_(self, sender) -> None:
        rem_id = sender.representedObject()
        if rem_id and self.daemon is not None:
            threading.Thread(
                target=self.daemon.cancel_reminder_by_id,
                args=(str(rem_id),),
                daemon=True,
            ).start()

    def onOpenInbox_(self, sender) -> None:
        target_path, _ = resolve_note_path(self.settings.obsidian_inbox_path)
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if not target_path.exists():
                target_path.write_text("# Hey Note 速记收件箱\n", encoding="utf-8")
            subprocess.Popen(
                ["open", str(target_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._update_activity_ui(f"已打开 {target_path.name}")
        except OSError as exc:
            self._update_activity_ui(f"打开速记文件失败: {exc}")

    def onEditCommands_(self, sender) -> None:
        cmd_path = resolve_commands_path(
            configured_path=self.settings.commands_path,
            project_root=PROJECT_ROOT,
        )
        try:
            cmd_path.parent.mkdir(parents=True, exist_ok=True)
            if not cmd_path.exists():
                example_path = PROJECT_ROOT / "commands.example.yaml"
                if example_path.is_file():
                    cmd_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
                else:
                    cmd_path.write_text("apps: {}\nurls: {}\nfolders: {}\nactions: {}\n", encoding="utf-8")
            subprocess.Popen(
                ["open", str(cmd_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._update_activity_ui(f"已打开 {cmd_path.name}")
        except OSError as exc:
            self._update_activity_ui(f"打开指令表失败: {exc}")

    def onEditMemory_(self, sender) -> None:
        mem_path = resolve_memory_path(
            configured_path=self.settings.memory_path,
            project_root=PROJECT_ROOT,
        )
        try:
            mem_path.parent.mkdir(parents=True, exist_ok=True)
            if not mem_path.exists():
                example_path = PROJECT_ROOT / "memory.example.md"
                if example_path.is_file():
                    mem_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
                else:
                    mem_path.write_text("# 个人记忆（供露西参考）\n", encoding="utf-8")
            subprocess.Popen(
                ["open", str(mem_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._update_activity_ui(f"已打开 {mem_path.name}")
        except OSError as exc:
            self._update_activity_ui(f"打开个人记忆失败: {exc}")

    def onReloadTools_(self, sender) -> None:
        if self.daemon is not None:
            threading.Thread(target=self.daemon.reload_extensions, daemon=True).start()

    def onToggleAutostart_(self, sender) -> None:
        if is_autostart_enabled():
            ok, msg = disable_autostart()
            if ok:
                self.autostart_item.setState_(NSOffState)
                self._update_activity_ui("已关闭开机自启")
                if self.hud is not None:
                    self.hud.show_toast("已关闭开机自启")
            else:
                self._update_activity_ui(f"关闭自启失败: {msg}")
        else:
            ok, msg = enable_autostart(self.app_bundle_path)
            if ok:
                self.autostart_item.setState_(NSOnState)
                self._update_activity_ui("已开启开机自启")
                if self.hud is not None:
                    self.hud.show_toast("已开启开机自启（下次登录生效）")
            else:
                self._update_activity_ui(f"开启自启失败: {msg}")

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

    def shutdown(self) -> None:
        if self._hotkey_retry_timer is not None:
            self._hotkey_retry_timer.invalidate()
            self._hotkey_retry_timer = None
        if self.hotkeys is not None:
            self.hotkeys.stop()
        if self.quick_panel is not None:
            self.quick_panel.hide_panel(restore_focus=False)
        if self.hud is not None:
            self.hud.hide(force=True)
        if self.daemon is not None:
            self.daemon.stop()

    def onQuit_(self, sender) -> None:
        self.shutdown()
        NSApplication.sharedApplication().terminate_(None)


def main() -> None:
    settings = Settings.from_env()
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    controller = HeyNoteMenuBarController.alloc().initWithSettings_(settings)
    app.setDelegate_(controller)

    def _handle_sigint(signum, frame) -> None:
        controller.shutdown()
        AppHelper.callAfter(app.terminate_, None)

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    def _fallback_launch(_timer) -> None:
        if not controller._launched:
            print("[MenuBar] applicationDidFinishLaunching_ missed; running fallback launch")
            controller.ensureLaunched()

    NSTimer.scheduledTimerWithTimeInterval_repeats_block_(1.5, False, _fallback_launch)

    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
