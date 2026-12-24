"""Main voice daemon for hey-note (CLI & macOS menu bar)."""

from __future__ import annotations

from collections.abc import Callable
import itertools
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from .config import Settings
from .input_injector import paste_text_and_maybe_send, press_send_key
from .llm import DeepSeekBrain
from .router import (
    execute_open_app,
    extract_open_action,
    match_intent,
    split_trailing_send,
    strip_wake_prefix,
)
from .sounds import play_done, play_sleep, play_wake
from .stt import SenseVoiceSTT
from .tts import DoubaoStreamingTTS
from .wake_vad import UtteranceCollector, WakeWordDetector

STATE_IDLE = "IDLE"
STATE_LISTENING = "LISTENING"
STATE_DICTATING = "DICTATING"
STATE_THINKING = "THINKING"
STATE_SPEAKING = "SPEAKING"
STATE_MUTED = "MUTED"

_STATE_LABELS = {
    STATE_IDLE: '待机 · 等待 "hey note"',
    STATE_LISTENING: "正在听你说…",
    STATE_DICTATING: "语音输入中…（说完自动上屏）",
    STATE_THINKING: "思考中…",
    STATE_SPEAKING: "播报中…",
    STATE_MUTED: "已暂停语音唤醒",
}


class HeyNoteDaemon:
    def __init__(
        self,
        settings: Settings,
        on_state_change: Callable[[str, str], None] | None = None,
        on_activity: Callable[[str], None] | None = None,
        on_toast: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self._on_state_change = on_state_change
        self._on_activity = on_activity
        self._on_toast = on_toast
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.cancel_event = threading.Event()
        self.state_lock = threading.Lock()
        self.state = STATE_IDLE
        self.muted = False
        self.use_cmd_enter = False
        self.followup_mode = False
        self._turn_id = 0
        self.worker_thread: threading.Thread | None = None

        print("[Init] 正在加载本地唤醒模型 (hey note)...")
        self.wake = WakeWordDetector(
            kws_dir=settings.kws_dir,
            keywords_file=settings.keywords_file,
            sample_rate=settings.sample_rate,
        )
        print("[Init] 正在加载 Silero VAD...")
        self.vad = UtteranceCollector(
            vad_path=settings.vad_path,
            sample_rate=settings.sample_rate,
            threshold=settings.vad_threshold,
            min_silence_duration=settings.vad_min_silence_sec,
            max_speech_duration=settings.max_utterance_seconds,
        )
        # Dedicated dictation VAD: calmer 1.4s pause & longer 45s max segment
        self.dictate_vad = UtteranceCollector(
            vad_path=settings.vad_path,
            sample_rate=settings.sample_rate,
            threshold=settings.vad_threshold,
            min_silence_duration=1.4,
            max_speech_duration=45.0,
        )
        print("[Init] 正在加载 SenseVoice-small 本地识别模型...")
        self.stt = SenseVoiceSTT(stt_dir=settings.stt_dir, num_threads=4)

        self.brain: DeepSeekBrain | None = (
            DeepSeekBrain(
                api_key=settings.deepseek_api_key,
                model=settings.deepseek_model,
                base_url=settings.deepseek_base_url,
                disable_thinking=settings.deepseek_disable_thinking,
            )
            if settings.has_deepseek_key
            else None
        )
        self.tts: DoubaoStreamingTTS | None = (
            DoubaoStreamingTTS(
                api_key=settings.doubao_api_key,
                base_url=settings.doubao_base_url,
                model_id=settings.doubao_model_id,
                voice=settings.doubao_voice,
                sample_rate=settings.tts_sample_rate,
            )
            if settings.has_doubao_key
            else None
        )

    def _emit_state(self, state: str, label: str | None = None) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(state, label or _STATE_LABELS.get(state, state))
            except Exception:
                pass

    def _emit_activity(self, text: str) -> None:
        if self._on_activity is not None:
            try:
                self._on_activity(text)
            except Exception:
                pass

    def _emit_toast(self, text: str) -> None:
        if self._on_toast is not None:
            try:
                self._on_toast(text)
            except Exception:
                pass

    def _set_state(self, new_state: str, label: str | None = None) -> None:
        with self.state_lock:
            if new_state == STATE_IDLE and self.muted:
                self.state = STATE_MUTED
            else:
                self.state = new_state
            effective = self.state
        self._emit_state(effective, label)

    def _get_state(self) -> str:
        with self.state_lock:
            return self.state

    def _next_turn_id(self) -> int:
        with self.state_lock:
            self._turn_id += 1
            return self._turn_id

    def _is_turn_active(self, turn_id: int) -> bool:
        with self.state_lock:
            return self._turn_id == turn_id

    def _set_state_for_turn(self, turn_id: int, new_state: str) -> bool:
        with self.state_lock:
            if self._turn_id != turn_id:
                return False
            if new_state == STATE_IDLE and self.muted:
                self.state = STATE_MUTED
            else:
                self.state = new_state
            effective = self.state
        self._emit_state(effective)
        return True

    def _begin_thinking_turn(self) -> int:
        with self.state_lock:
            self._turn_id += 1
            self.state = STATE_THINKING
            turn_id = self._turn_id
        self._emit_state(STATE_THINKING)
        return turn_id

    def _warmup_connections(self) -> None:
        if self.brain is not None:
            threading.Thread(target=self.brain.warmup, daemon=True).start()
        if self.tts is not None:
            threading.Thread(target=self.tts.warmup, daemon=True).start()

    def _enter_followup_after_guard(self, turn_id: int, guard_sec: float = 0.35) -> None:
        # Short guard window so Mac mini chime/speaker reverberation doesn't trigger follow-up VAD
        time.sleep(guard_sec)
        if not self.stop_event.is_set() and self._is_turn_active(turn_id):
            if self.muted:
                self._set_state_for_turn(turn_id, STATE_MUTED)
            else:
                self._drain_audio_queue()
                self._start_listening(followup=True)

    def _drain_audio_queue(self) -> None:
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        chunk = np.copy(indata[:, 0])
        try:
            self.audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(chunk)
            except queue.Empty:
                pass

    def _start_listening(self, followup: bool = False) -> None:
        self._next_turn_id()
        self.followup_mode = followup
        self.wake.reset()
        self.vad.reset()
        self._set_state(
            STATE_LISTENING,
            f"追问中…（{self.settings.followup_seconds:.0f}秒内可直接说）" if followup else None,
        )
        if followup:
            print(f"[State] 追问窗口已开启（{self.settings.followup_seconds:.0f}秒内可直接继续说）...")
        else:
            print("[State] 正在听你说...")

    def _start_dictating(self) -> None:
        self._next_turn_id()
        self.followup_mode = False
        self.wake.reset()
        self.dictate_vad.reset()
        self._set_state(STATE_DICTATING)
        print("[State] 语音输入模式已开启，请说话（说完自动粘贴；结尾说“并发送”可直接发送）...")
        self._emit_activity("等待语音输入…")

    def _trigger_barge_in(self, reason: str, start_listen: bool = True) -> None:
        print(f"[Interrupt] {reason} -> 立即打断播报")
        self._next_turn_id()
        self.cancel_event.set()
        if start_listen:
            play_wake()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        self.wake.reset()
        self._drain_audio_queue()
        if start_listen:
            self._start_listening(followup=False)
        else:
            self._set_state(STATE_IDLE)

    def _speak_notice(self, turn_id: int, text: str) -> None:
        if self.tts is None:
            print(f"[Reply] {text}")
            return
        self.cancel_event.clear()
        if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
            return
        self.tts.speak_stream([text], self.cancel_event)

    def _perform_injection(
        self,
        turn_id: int,
        body: str,
        auto_send: bool,
        from_dictate: bool = False,
    ) -> None:
        if not body and auto_send:
            ok, reason = press_send_key(use_cmd_enter=self.use_cmd_enter)
            if ok:
                print("[Input] 已触发发送")
                self._emit_activity("已点击发送")
                self._emit_toast("已点击发送")
                play_done()
                self._set_state_for_turn(turn_id, STATE_IDLE)
            elif reason == "accessibility_required":
                print("[Input] 缺少辅助功能权限，已打开系统设置。")
                self._emit_activity("需要开启辅助功能权限")
                self._emit_toast("需要开启辅助功能权限")
                self._speak_notice(
                    turn_id,
                    "请先在系统设置里开启辅助功能权限，再试一次语音输入。",
                )
                self._set_state_for_turn(turn_id, STATE_IDLE)
            else:
                print(f"[Input] 发送失败: {reason}")
                self._emit_activity(f"发送失败: {reason}")
                play_sleep()
                self._set_state_for_turn(turn_id, STATE_IDLE)
            return

        ok, reason = paste_text_and_maybe_send(
            body,
            send=auto_send,
            use_cmd_enter=self.use_cmd_enter,
        )
        if ok:
            snippet = body if len(body) <= 22 else body[:22] + "…"
            if auto_send:
                print(f"[Input] 已输入并发送: {body}")
                self._emit_activity(f"已发送：{snippet}")
                self._emit_toast("已输入并发送")
                play_done()
                self._set_state_for_turn(turn_id, STATE_IDLE)
            else:
                print(f"[Input] 已输入: {body}（8秒内说“发送”即可发出）")
                self._emit_activity(f"已输入：{snippet}")
                self._emit_toast("已输入（说“发送”可发出）")
                play_done()
                if from_dictate or not self.muted:
                    self._enter_followup_after_guard(turn_id, guard_sec=0.35)
                else:
                    self._set_state_for_turn(turn_id, STATE_IDLE)
        elif reason == "accessibility_required":
            print("[Input] 缺少辅助功能权限，已打开系统设置。")
            self._emit_activity("需要开启辅助功能权限")
            self._emit_toast("需要开启辅助功能权限")
            self._speak_notice(
                turn_id,
                "请先在系统设置里开启辅助功能权限，再试一次语音输入。",
            )
            self._set_state_for_turn(turn_id, STATE_IDLE)
        else:
            print(f"[Input] 输入失败: {reason}")
            self._emit_activity(f"输入失败: {reason}")
            play_sleep()
            self._set_state_for_turn(turn_id, STATE_IDLE)

    def _handle_dictation(self, audio: np.ndarray, turn_id: int) -> None:
        if not self._is_turn_active(turn_id):
            return
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            cleaned = strip_wake_prefix(text)
            if not self._is_turn_active(turn_id):
                return
            if not cleaned:
                print(f"[Dictate | {stt_ms}ms] (空内容，回到待机)")
                self._emit_activity("未识别到语音输入")
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            print(f"[Dictate | {stt_ms}ms] {cleaned}")
            intent = match_intent(cleaned, self.settings.app_aliases)
            if intent.kind == "sleep":
                print("[Dictate] 已取消输入")
                self._emit_activity("已取消语音输入")
                play_sleep()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            body, auto_send = split_trailing_send(cleaned)
            self._perform_injection(turn_id, body, auto_send, from_dictate=True)
        except Exception as exc:
            print(f"[Error] 语音输入出错: {exc}")
            if self._is_turn_active(turn_id):
                play_sleep()
                self._set_state_for_turn(turn_id, STATE_IDLE)

    def _handle_utterance(self, audio: np.ndarray, turn_id: int) -> None:
        if not self._is_turn_active(turn_id):
            return
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            cleaned = strip_wake_prefix(text)
            if not self._is_turn_active(turn_id):
                return
            if not cleaned:
                print(f"[STT {stt_ms}ms] (空内容，回到待机)")
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            print(f"[User | {stt_ms}ms] {cleaned}")
            self._emit_activity(f"问：{cleaned[:22]}{'…' if len(cleaned) > 22 else ''}")
            self._emit_state(STATE_THINKING, f"问：{cleaned}")

            intent = match_intent(cleaned, self.settings.app_aliases)
            if intent.kind == "open_app":
                ok = execute_open_app(intent.target)
                if ok:
                    print(f"[Local] 已打开 {intent.target}")
                    self._emit_activity(f"已打开 {intent.target}")
                    self._emit_toast(f"已打开 {intent.target}")
                    play_done()
                    self._enter_followup_after_guard(turn_id, guard_sec=0.35)
                else:
                    print(f"[Local] 打开 {intent.target} 失败")
                    self._emit_activity(f"打开 {intent.target} 失败")
                    play_sleep()
                    self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            if intent.kind == "sleep":
                print("[Local] 已休眠待机")
                self._emit_activity("已回到待机")
                play_sleep()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            if intent.kind == "clear_memory":
                if self.brain is not None:
                    self.brain.clear_memory()
                print("[Local] 已清空对话记忆")
                self._emit_activity("已清空对话记忆")
                self._emit_toast("已清空对话记忆")
                play_done()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            if intent.kind == "dictate_mode":
                play_wake()
                self._drain_audio_queue()
                self._start_dictating()
                return

            if intent.kind == "send_now":
                self._perform_injection(turn_id, "", auto_send=True)
                return

            if intent.kind == "type_text":
                self._perform_injection(turn_id, intent.target, auto_send=intent.auto_send)
                return

            if self.brain is None:
                self._speak_notice(
                    turn_id,
                    "你还没把 DeepSeek 密钥填进配置里，现在只能帮你执行打开软件和语音输入这类本地指令哦。",
                )
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            self.cancel_event.clear()
            self.wake.reset()

            turn_t0 = time.perf_counter()
            sentences = self.brain.stream_sentences(cleaned, self.cancel_event)
            first_chunk = next(sentences, None)
            llm_first_ms = int((time.perf_counter() - turn_t0) * 1000)
            if not self._is_turn_active(turn_id) or self.cancel_event.is_set():
                return

            if first_chunk is not None:
                action_app, remaining = extract_open_action(
                    first_chunk, self.settings.app_aliases.keys()
                )
                if action_app is not None:
                    self.cancel_event.set()
                    ok = execute_open_app(action_app)
                    if ok:
                        print(f"[LLM->Local | {llm_first_ms}ms] 已打开 {action_app}")
                        self._emit_activity(f"已打开 {action_app}")
                        self._emit_toast(f"已打开 {action_app}")
                        play_done()
                        self._enter_followup_after_guard(turn_id, guard_sec=0.35)
                    else:
                        print(f"[LLM->Local] 打开 {action_app} 失败")
                        self._emit_activity(f"打开 {action_app} 失败")
                        play_sleep()
                        self._set_state_for_turn(turn_id, STATE_IDLE)
                    return
                if not remaining:
                    sentence_stream = sentences
                else:
                    sentence_stream = itertools.chain([remaining], sentences)
            else:
                sentence_stream = iter(())

            if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
                return

            first_audio_ms: list[int] = []

            def _on_first_audio() -> None:
                if not first_audio_ms:
                    ms = int((time.perf_counter() - turn_t0) * 1000)
                    first_audio_ms.append(ms)
                    print(f"[Timing] LLM首句={llm_first_ms}ms | 首声={ms}ms", flush=True)

            def _on_sentence_spoken(sentence: str) -> None:
                print(f"[Hey Note] {sentence}", flush=True)
                self._emit_state(STATE_SPEAKING, sentence)

            if self.tts is not None:
                spoken, interrupted = self.tts.speak_stream(
                    sentence_stream,
                    self.cancel_event,
                    on_sentence_spoken=_on_sentence_spoken,
                    on_first_audio=_on_first_audio,
                )
            else:
                parts: list[str] = []
                interrupted = False
                for s in sentence_stream:
                    if self.cancel_event.is_set() or not self._is_turn_active(turn_id):
                        interrupted = True
                        break
                    print(f"[Hey Note | 无TTS] {s}", flush=True)
                    parts.append(s)
                spoken = "".join(parts)

            self.brain.commit_assistant_turn(cleaned, spoken, interrupted=interrupted)
            if spoken:
                self._emit_activity(f"答：{spoken[:22]}{'…' if len(spoken) > 22 else ''}")

            if not interrupted and not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._enter_followup_after_guard(turn_id, guard_sec=0.35)
            elif not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._set_state_for_turn(turn_id, STATE_IDLE)
        except Exception as exc:
            print(f"[Error] 处理请求时出错: {exc}")
            if self._is_turn_active(turn_id):
                play_sleep()
                self._set_state_for_turn(turn_id, STATE_IDLE)

    # --- Public controls for Menu Bar UI ---

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self._next_turn_id()
            self.cancel_event.set()
            self.wake.reset()
            self._set_state(STATE_MUTED)
            self._emit_activity("已暂停语音唤醒")
        else:
            self.wake.reset()
            self._drain_audio_queue()
            self._set_state(STATE_IDLE)
            self._emit_activity("已恢复语音唤醒")

    def set_use_cmd_enter(self, use_cmd_enter: bool) -> None:
        self.use_cmd_enter = use_cmd_enter
        label = "⌘ + 回车" if use_cmd_enter else "回车 (Return)"
        self._emit_activity(f"发送键已切换为 {label}")

    def trigger_wake_manual(self) -> None:
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self._trigger_barge_in("菜单栏手动唤醒", start_listen=True)
            return
        play_wake()
        self._warmup_connections()
        self._drain_audio_queue()
        self._start_listening(followup=False)

    def trigger_wake_toggle(self) -> None:
        """Toggle handler for Option+Space global hotkey."""
        state = self._get_state()
        if state in (STATE_LISTENING, STATE_DICTATING):
            play_sleep()
            self._next_turn_id()
            self.wake.reset()
            self._set_state(STATE_IDLE)
            return
        if state in (STATE_SPEAKING, STATE_THINKING):
            self._trigger_barge_in("快捷键打断", start_listen=True)
            return
        play_wake()
        self._warmup_connections()
        self._drain_audio_queue()
        self._start_listening(followup=False)

    def trigger_dictate_manual(self) -> None:
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self.cancel_event.set()
            if self.worker_thread is not None and self.worker_thread.is_alive():
                self.worker_thread.join(timeout=1.0)
        play_wake()
        self._drain_audio_queue()
        self._start_dictating()

    def trigger_interrupt_manual(self) -> None:
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING, STATE_LISTENING, STATE_DICTATING):
            self._trigger_barge_in("菜单栏手动停止", start_listen=False)

    def trigger_open_app(self, app_name: str) -> None:
        ok = execute_open_app(app_name)
        if ok:
            play_done()
            self._emit_activity(f"已打开 {app_name}")
            self._emit_toast(f"已打开 {app_name}")
        else:
            play_sleep()
            self._emit_activity(f"打开 {app_name} 失败")

    def trigger_clear_memory(self) -> None:
        if self.brain is not None:
            self.brain.clear_memory()
        play_done()
        self._emit_activity("已清空对话记忆")
        self._emit_toast("已清空对话记忆")

    def stop(self) -> None:
        self.stop_event.set()
        self.cancel_event.set()

    def _stdin_watcher(self) -> None:
        if not sys.stdin.isatty():
            return
        while not self.stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            state = self._get_state()
            if state in (STATE_SPEAKING, STATE_THINKING):
                self._trigger_barge_in("手动回车打断")
            elif state in (STATE_IDLE, STATE_MUTED):
                play_wake()
                self._warmup_connections()
                self._drain_audio_queue()
                self._start_listening(followup=False)

    def run(self, enable_stdin: bool = True) -> None:
        print("=" * 52)
        print('Hey Note 已启动（说 "hey note" 唤醒；按回车也可手动唤醒/打断；Ctrl+C 退出）')
        print(f"  音色: {self.settings.doubao_voice} ({'已就绪' if self.tts else '未配置'})")
        thinking_label = "思考已关" if self.settings.deepseek_disable_thinking else "思考已开"
        brain_status = (
            f"DeepSeek ({self.settings.deepseek_model}, {thinking_label}) 已就绪"
            if self.brain
            else f"DeepSeek ({self.settings.deepseek_model}) 未配置 DEEPSEEK_API_KEY，仅本地快指令可用"
        )
        print(f"  大脑: {brain_status}")
        print("=" * 52)

        self._emit_state(STATE_IDLE)
        if enable_stdin:
            stdin_thread = threading.Thread(target=self._stdin_watcher, daemon=True)
            stdin_thread.start()
        self._warmup_connections()

        try:
            with sd.InputStream(
                samplerate=self.settings.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.settings.chunk_samples,
                callback=self._audio_callback,
            ):
                while not self.stop_event.is_set():
                    try:
                        chunk = self.audio_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    state = self._get_state()
                    if state == STATE_MUTED:
                        continue
                    if state == STATE_IDLE:
                        hit = self.wake.accept_chunk(chunk)
                        if hit:
                            print(f"[Wake] 检测到唤醒词: {hit}")
                            play_wake()
                            self._warmup_connections()
                            self._drain_audio_queue()
                            self._start_listening(followup=False)
                    elif state == STATE_LISTENING:
                        timeout = (
                            self.settings.followup_seconds
                            if self.followup_mode
                            else self.settings.initial_listen_timeout
                        )
                        status, utterance = self.vad.accept_chunk(chunk, initial_timeout=timeout)
                        if status == "utterance" and utterance is not None:
                            turn_id = self._begin_thinking_turn()
                            self.worker_thread = threading.Thread(
                                target=self._handle_utterance,
                                args=(utterance, turn_id),
                                daemon=True,
                            )
                            self.worker_thread.start()
                        elif status == "timeout":
                            if not self.followup_mode:
                                play_sleep()
                            print("[State] 未检测到说话，回到待机。")
                            self.wake.reset()
                            self._set_state(STATE_IDLE)
                    elif state == STATE_DICTATING:
                        status, utterance = self.dictate_vad.accept_chunk(
                            chunk, initial_timeout=10.0
                        )
                        if status == "utterance" and utterance is not None:
                            turn_id = self._begin_thinking_turn()
                            self.worker_thread = threading.Thread(
                                target=self._handle_dictation,
                                args=(utterance, turn_id),
                                daemon=True,
                            )
                            self.worker_thread.start()
                        elif status == "timeout":
                            play_sleep()
                            print("[State] 未检测到语音输入，回到待机。")
                            self._emit_activity("语音输入超时")
                            self.wake.reset()
                            self._set_state(STATE_IDLE)
                    elif state in (STATE_THINKING, STATE_SPEAKING):
                        hit = self.wake.accept_chunk(chunk)
                        if hit:
                            self._trigger_barge_in(f"检测到唤醒词 {hit}")
        except KeyboardInterrupt:
            print("\n[Exit] 正在退出 Hey Note...")
        finally:
            self.stop_event.set()
            self.cancel_event.set()
            if self.brain is not None:
                self.brain.close()
            if self.tts is not None:
                self.tts.close()
            print("[Exit] 已安全退出。")


def main() -> None:
    settings = Settings.from_env()
    daemon = HeyNoteDaemon(settings)
    daemon.run(enable_stdin=True)


if __name__ == "__main__":
    main()
