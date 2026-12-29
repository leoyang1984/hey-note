"""Main voice daemon for hey-note (CLI & macOS menu bar) with Hardware AEC & Bidi WS."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta
import itertools
import json
import queue
import re
import struct
import threading
import time
import traceback
from pathlib import Path

import httpx
import numpy as np

from . import performance as perf
from .agent import ConversationEngine, _wants_deep_thinking
from .audio_bridge import BaseAudioIO, create_audio_io
from .commands import load_command_table
from .config import Settings, set_dotenv_value
from .device_gateway import DeviceGateway, build_state_snapshot, ensure_pairing_token
from .extensions import ExtensionLoadReport, load_extensions_into_registry
from .input_injector import (
    LastInjectionTracker,
    get_frontmost_context,
    paste_text_and_maybe_send,
    press_send_key,
    press_undo_key,
    read_selected_text,
    read_selection_with_context,
)
from .llm import DeepSeekBrain, prepare_markdown_for_speech
from .memory import load_personal_memory
from .obsidian_note import (
    LastNoteTracker,
    append_quick_note,
    format_note_body,
    read_today_notes,
    search_recent_notes,
    strip_note_command_tail,
)
from .polish import DictationPolisher, VocabularyStore, get_frontmost_app_name
from .reminders import (
    Reminder,
    ReminderStore,
    format_reminder_added_speech,
    format_reminder_due_speech,
    format_reminder_time,
    format_reminders_list_speech,
    resolve_reminders_path,
)
from .system_tools import (
    control_system_volume,
    execute_open_folder,
    execute_open_url,
    execute_system_action,
    format_time_speech,
    format_volume_speech,
    get_current_time_info,
)
from .router import (
    execute_open_app,
    extract_open_action,
    match_intent,
    match_wake_phrase,
    split_trailing_send,
    strip_wake_prefix,
)
from .sounds import play_done, play_ready_tone, play_sleep, play_wake
from .stt import SenseVoiceSTT, TinyASRSTT, create_stt
from .tools import build_core_registry
from .vocab_learner import VocabCandidateStore
from .web_tools import run_w2k_collect
from .home_assistant import HomeLight, light_status
from .interaction import (
    ContextSnapshot,
    TurnCallbacks,
    TurnRequest,
    resolve_default_output_mode,
)
from .tts import (
    DoubaoStreamingTTS,
    NeuTTSStreamingTTS,
    register_offline_tts,
    speak_offline_say,
)
from .semantic_pause import should_hold_pause
from .turn_pause import PauseCandidate, PauseCapture
from .turn_playback import PlaybackGate, TurnPlayback, run_turn_tool, tool_turn_cancelled
from .voice_cues import VOICE_CUES, VoiceCuePlayer
from .wake_vad import UtteranceCollector, WakeWordDetector

STATE_IDLE = "IDLE"
STATE_LISTENING = "LISTENING"
STATE_DICTATING = "DICTATING"
STATE_NOTE_CAPTURING = "NOTE_CAPTURING"
STATE_PANEL_LISTENING = "PANEL_LISTENING"
STATE_THINKING = "THINKING"

_TEACH_VOCAB_RE = re.compile(
    r"(?:以后|记住|帮我记|词表|规则|把).{0,18}(?:听到|听成|听错|当作|当成|就是|其实是|纠正|改成|映射|删掉|删除|移除|去掉)"
    r"|(?:单独)?(?:听到|听成|听错).{1,14}(?:当作|当成|就是|其实是|改成)"
    r"|(?:词表|纠错规则).{0,12}(?:看|查|列表|哪些|删|移|建议|采纳|忽略|在不在)"
    r"|(?:删掉|删除|移除|去掉|查看|看看).{0,10}(?:词表|纠错规则)"
)


def _is_vocab_meta_utterance(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if re.match(r"^/vocab\b", s, re.IGNORECASE):
        return True
    return bool(_TEACH_VOCAB_RE.search(s))
STATE_SPEAKING = "SPEAKING"
STATE_MUTED = "MUTED"
_BARGE_PREROLL_CHUNKS = 12  # 1.2 s at 100 ms per AEC frame
_PANEL_SESSION_IDLE_SEC = 1800.0  # 30 minutes
_HTTP_5XX_RE = re.compile(r"\bHTTP 5\d\d\b")
_CANCELLED_TURN = threading.Event()
_CANCELLED_TURN.set()
_turn_audio_ctx = threading.local()


def format_turn_error_message(exc: BaseException) -> tuple[str, str]:
    """Classify a voice turn exception into (spoken_zh, short_ui_label)."""
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return ("请求超时了，请稍后再试。", "请求超时")
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError, ConnectionError)) or (
        isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)
    ):
        return ("现在连不上网络，请检查网络连接。", "网络连接失败")
    err_str = str(exc)
    if "HTTP 401" in err_str or "HTTP 403" in err_str:
        return ("接口密钥无效或权限不足，请检查配置。", "接口认证失败")
    if "HTTP 429" in err_str:
        return ("请求太频繁或额度不足，请稍后再试。", "接口限流或额度不足")
    if _HTTP_5XX_RE.search(err_str):
        return ("云端服务暂时异常，请稍后再试。", "云端服务异常")
    return ("刚才处理出错了，请再试一次。", "处理出错")


def _is_silent_turn() -> bool:
    return bool(getattr(_turn_audio_ctx, "silent", False))

_STATE_LABELS = {
    STATE_IDLE: '待机 · 等待 "你好露西"',
    STATE_LISTENING: "正在听你说…",
    STATE_DICTATING: "语音输入中…（说完自动上屏）",
    STATE_NOTE_CAPTURING: "语音速记中…（说完自动存入 Obsidian）",
    STATE_PANEL_LISTENING: "文字窗语音输入中…（说完填入输入框）",
    STATE_THINKING: "思考中…",
    STATE_SPEAKING: "播报中…",
    STATE_MUTED: "已暂停语音唤醒",
}


class HeyNoteDaemon:
    _pause_capture: PauseCapture | None = None
    _on_demand_panel_speech: bool = False
    _last_archived_web: dict[str, str] | None = None
    _last_archived_web_ts: float = 0.0
    _held_listen_audio: list[np.ndarray] | None = None
    _held_listen_text: str = ""
    _held_listen_stt_ms: int = 0
    _held_listen_extensions: int = 0
    _wake_probe_chunks: list[np.ndarray] | None = None
    _wake_probe_pre_chunks: list[np.ndarray] | None = None
    _wake_probe_checked: int = 0
    _wake_probe_first_speech: bool = False
    _wake_probe_post_speech: int = 0
    _wake_probe_max_rms: float = 0.0
    _idle_preroll: deque[np.ndarray] | None = None
    _listening_from_one_breath: bool = False
    wake_probe_vad: UtteranceCollector | None = None

    def __init__(
        self,
        settings: Settings,
        on_state_change: Callable[[str, str], None] | None = None,
        on_activity: Callable[[str], None] | None = None,
        on_toast: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.performance = perf.TurnMonitor()
        self._on_state_change = on_state_change
        self._on_activity = on_activity
        self._on_toast = on_toast
        self.stop_event = threading.Event()
        self._turn_cancel = threading.Event()
        self._playback_gate = PlaybackGate()
        self.state_lock = threading.Lock()
        self.state = STATE_IDLE
        self.muted = False
        self.use_cmd_enter = False
        self.direct_barge_in_enabled = True
        self.dictation_polish_enabled = settings.dictation_polish_enabled
        self.ready_tone_enabled = settings.ready_tone_enabled
        self.current_voice = settings.doubao_voice
        self.followup_mode = False
        self.last_injection = LastInjectionTracker()
        self._turn_id = 0
        self._speaking_started_at = 0.0
        self._pending_listen_mode = "listen"
        self._barge_preroll: deque[np.ndarray] = deque(maxlen=_BARGE_PREROLL_CHUNKS)
        self._barge_speech_streak = 0
        self._idle_wake_busy = False
        self._held_listen_audio = None
        self._held_listen_text = ""
        self._held_listen_stt_ms = 0
        self._held_listen_extensions = 0
        self._wake_probe_chunks = None
        self._wake_probe_pre_chunks = None
        self._wake_probe_checked = 0
        self._wake_probe_first_speech = False
        self._wake_probe_post_speech = 0
        self._wake_probe_max_rms = 0.0
        self._idle_preroll = deque(maxlen=12)
        self._listening_from_one_breath = False
        self._ext_report = ExtensionLoadReport()
        self.worker_thread: threading.Thread | None = None
        self.audio_io: BaseAudioIO | None = None
        self._prewarmed_ws = None
        self._ws_lock = threading.Lock()

        print("[Init] 正在加载本地中文唤醒模型 (你好露西)...")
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
        # Dedicated barge-in VAD for wake-word-free direct interruption (requires AEC)
        self.barge_vad = UtteranceCollector(
            vad_path=settings.vad_path,
            sample_rate=settings.sample_rate,
            threshold=settings.barge_in_vad_threshold,
            min_silence_duration=0.4,
            min_speech_duration=0.2,
        )
        # Stage-2 SenseVoice wake fallback VAD (catches natural Chinese "你好露西")
        self.idle_vad = UtteranceCollector(
            vad_path=settings.vad_path,
            sample_rate=settings.sample_rate,
            threshold=0.50,
            min_silence_duration=0.45,
            min_speech_duration=0.20,
            max_speech_duration=3.5,
        )
        # Fast Silero VAD for one-breath wake continuation probe (60ms speech confirm)
        self.wake_probe_vad = UtteranceCollector(
            vad_path=settings.vad_path,
            sample_rate=settings.sample_rate,
            threshold=0.45,
            min_silence_duration=0.30,
            min_speech_duration=0.06,
        )
        self.vocab = VocabularyStore(settings.vocabulary_path)
        self.vocab.add_reload_listener(self._sync_vocab_hot_reload)
        self.vocab_learner = VocabCandidateStore(settings.project_root / "vocab_candidates.json")
        vocab_terms = " ".join(e.term for e in self.vocab.entries if e.term)
        self.stt: SenseVoiceSTT | TinyASRSTT = create_stt(
            settings,
            extra_context_words=vocab_terms,
            num_threads=4,
        )
        self.personal_memory, self.memory_path, self.memory_truncated = load_personal_memory(
            configured_path=settings.memory_path,
            project_root=settings.project_root,
        )
        self.command_table = load_command_table(
            configured_path=settings.commands_path,
            project_root=settings.project_root,
            base_apps=settings.app_aliases,
        )
        self.reminders = ReminderStore(
            resolve_reminders_path(settings.reminders_path, settings.project_root)
        )
        self.last_note = LastNoteTracker()
        self._last_selection: dict[str, str] | None = None
        self._last_selection_ts: float = 0.0
        self._pending_due_reminders: deque[Reminder] = deque()
        self._reminder_lock = threading.Lock()
        self.walkie_mode: str = "chat"
        self._deep_thinking_active: bool = False
        self._active_due_reminder: Reminder | None = None
        self._active_due_expires_at: float = 0.0
        self._force_finish_capture = threading.Event()
        self._offline_synced_today: int = 0
        self._offline_synced_date: str = time.strftime("%Y-%m-%d")
        self.device_gateway: DeviceGateway | None = None
        self._remote_audio_by_turn: dict[int, BaseAudioIO] = {}

        self.light = None
        if settings.light_entity_id:
            try:
                self.light = HomeLight(settings.light_entity_id)
            except ValueError:
                print("[Light] Invalid HA_LIGHT_ENTITY_ID; light control disabled.")
        self.registry = self._build_registry()
        self._ext_report = load_extensions_into_registry(
            self.registry,
            config_path=settings.custom_tools_path,
            project_root=settings.project_root,
            explicit_proxy=settings.web_proxy_url,
        )
        self.brain: DeepSeekBrain | None = (
            DeepSeekBrain(
                api_key=settings.deepseek_api_key,
                model=settings.deepseek_model,
                base_url=settings.deepseek_base_url,
                disable_thinking=settings.deepseek_disable_thinking,
                domain_vocab=self.vocab.domain_vocabulary_str(),
                vocab_hints=self.vocab.sounds_like_hints_str(),
                tools_schema=self.registry.openai_schemas(),
                capabilities_text=self.registry.describe_capabilities(),
                personal_memory=self.personal_memory,
            )
            if settings.has_deepseek_key
            else None
        )
        self.tts: DoubaoStreamingTTS | NeuTTSStreamingTTS | None = None
        self._offline_tts: NeuTTSStreamingTTS | None = None
        if settings.tts_provider == "neutts":
            try:
                neutts_engine = NeuTTSStreamingTTS(
                    repo=settings.neutts_repo,
                    language=settings.neutts_language,
                    speaker=settings.neutts_speaker,
                    neural_engine=settings.neutts_neural_engine,
                    sample_rate=settings.tts_sample_rate,
                )
                self.tts = neutts_engine
                self._offline_tts = neutts_engine
            except Exception as exc:
                print(f"[TTS] NeuTTS 初始化失败，回退到豆包 TTS: {exc}", flush=True)
        if self.tts is None and settings.has_doubao_key:
            self.tts = DoubaoStreamingTTS(
                api_key=settings.doubao_api_key,
                base_url=settings.doubao_base_url,
                model_id=settings.doubao_model_id,
                voice=settings.doubao_voice,
                sample_rate=settings.tts_sample_rate,
            )
            # Register lazy local NeuTTS as offline fallback (only loads if network fails).
            self._offline_tts = NeuTTSStreamingTTS(
                repo=settings.neutts_repo,
                language=settings.neutts_language,
                speaker=settings.neutts_speaker,
                neural_engine=settings.neutts_neural_engine,
                sample_rate=settings.tts_sample_rate,
            )
        register_offline_tts(self._offline_tts)
        if self.tts is not None:
            self.current_voice = self.tts.voice
        self.polisher = DictationPolisher(
            vocab=self.vocab,
            brain=self.brain,
            min_chars=settings.dictation_polish_min_chars,
        )
        self.agent: ConversationEngine | None = (
            ConversationEngine(self.brain, self.registry, max_tool_rounds=7)
            if self.brain is not None
            else None
        )
        # Isolated session state for QuickPanel so reading/follow-up chats never pollute voice history.
        self.panel_brain: DeepSeekBrain | None = (
            DeepSeekBrain(
                api_key=settings.deepseek_api_key,
                model=settings.deepseek_model,
                base_url=settings.deepseek_base_url,
                disable_thinking=settings.deepseek_disable_thinking,
                domain_vocab=self.vocab.domain_vocabulary_str(),
                vocab_hints=self.vocab.sounds_like_hints_str(),
                tools_schema=self.registry.openai_schemas(),
                capabilities_text=self.registry.describe_capabilities(),
                personal_memory=self.personal_memory,
            )
            if settings.has_deepseek_key
            else None
        )
        self.panel_agent: ConversationEngine | None = (
            ConversationEngine(self.panel_brain, self.registry, max_tool_rounds=7)
            if self.panel_brain is not None
            else None
        )
        self._panel_lock = threading.Lock()
        self._panel_turn_id = 0
        self._panel_cancel = threading.Event()
        self._panel_last_active_at = 0.0
        self._active_panel_context: ContextSnapshot | None = None
        self._on_demand_panel_speech = False
        self._panel_voice_callbacks: tuple[Callable[[str], None] | None, Callable[[str], None] | None, Callable[[], None] | None] = (None, None, None)
        self._panel_voice_stop = threading.Event()
        self._last_archived_web: dict[str, str] | None = None
        self._last_archived_web_ts = 0.0
        self.cues = VoiceCuePlayer(
            voice=self.current_voice,
            project_root=settings.project_root,
            sample_rate=settings.tts_sample_rate,
        )

    @property
    def aec_active(self) -> bool:
        return self.audio_io is not None and self.audio_io.aec_enabled

    def _emit_state(
        self, state: str, label: str | None = None, *, caption_text: str | None = None
    ) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(state, label or _STATE_LABELS.get(state, state))
            except Exception:
                pass
        self._notify_walkie_state()
        gw = self.device_gateway
        if gw is not None:
            if state == STATE_IDLE:
                gw.clear_caption_cache()
            else:
                watch_label = caption_text if caption_text is not None else label
                if watch_label:
                    if state == STATE_THINKING and watch_label.startswith("问："):
                        gw.send_caption("user", watch_label[2:])
                    elif state == STATE_SPEAKING:
                        gw.send_caption("assistant", watch_label)
                    elif state == STATE_THINKING:
                        gw.send_caption("status", watch_label)

    def _notify_walkie_state(self) -> None:
        gw = self.device_gateway
        if gw is not None:
            gw.broadcast_state()

    def _notify_walkie_result(
        self, kind: str, label: str, duration_ms: int = 2400
    ) -> None:
        gw = self.device_gateway
        if gw is not None:
            gw.send_result(kind, label, duration_ms=duration_ms)

    def _output_audio_io(self, turn_id: int, *, local_only: bool = False) -> TurnPlayback | None:
        target = None if local_only else self._remote_audio_by_turn.get(turn_id)
        if target is None:
            target = self.audio_io
        if target is None:
            return None
        return TurnPlayback(target, self._playback_gate, self._cancel_for_turn(turn_id))

    def _is_remote_turn(self, turn_id: int) -> bool:
        return turn_id in self._remote_audio_by_turn

    def handle_walkie_audio(
        self, audio: np.ndarray, intent: str, remote_io: BaseAudioIO
    ) -> None:
        if self.muted:
            return
        if audio.size < 4000:
            self._notify_walkie_result("error", "TOO SHORT", 1600)
            return
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self.performance.finish("cancelled", self._turn_id)
        turn_id = self._begin_thinking_turn("remote_ready")
        self._remote_audio_by_turn[turn_id] = remote_io

        def _worker() -> None:
            try:
                if intent == "note":
                    self._handle_quick_note_capture(audio, turn_id)
                elif intent == "dictate":
                    self._handle_dictation(audio, turn_id)
                else:
                    self._handle_utterance(audio, turn_id)
            finally:
                self._remote_audio_by_turn.pop(turn_id, None)

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _trigger_instant_capture(self, mode: str) -> None:
        """Start Obsidian note or dictation capture immediately with only the short chime."""
        target_state = STATE_NOTE_CAPTURING if mode == "note" else STATE_DICTATING
        state = self._get_state()
        if state == target_state:
            play_sleep()
            self.performance.finish("cancelled", self._turn_id)
            self._next_turn_id()
            self._force_finish_capture.clear()
            self.wake.reset()
            self.dictate_vad.reset()
            self.idle_vad.reset()
            self._set_state(STATE_IDLE)
            self._notify_walkie_result("error", "CANCELLED", 1200)
            return

        if state in (STATE_SPEAKING, STATE_THINKING):
            self.performance.finish("cancelled", self._turn_id)

        turn_id = self._next_turn_id()
        self._force_finish_capture.clear()

        def _launch() -> None:
            if self.stop_event.is_set() or not self._is_turn_active(turn_id):
                return
            if self.ready_tone_enabled and self.audio_io is not None:
                time.sleep(0.05)
                if self.stop_event.is_set() or not self._is_turn_active(turn_id):
                    return
                play_ready_tone(self._output_audio_io(turn_id, local_only=True),
                                cancel_event=self._cancel_for_turn(turn_id))
                time.sleep(0.06)
            else:
                play_wake()
                time.sleep(0.08)
            if self.stop_event.is_set() or not self._is_turn_active(turn_id):
                return
            self._drain_audio_queue()
            if mode == "note":
                self._start_note_capturing(expected_turn=turn_id)
            else:
                self._start_dictating(expected_turn=turn_id)

        self.worker_thread = threading.Thread(target=_launch, daemon=True)
        self.worker_thread.start()

    def _bump_offline_synced(self) -> int:
        today = time.strftime("%Y-%m-%d")
        if self._offline_synced_date != today:
            self._offline_synced_date = today
            self._offline_synced_today = 0
        self._offline_synced_today += 1
        return self._offline_synced_today

    @staticmethod
    def _load_pcm16_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
        """Load 16-bit PCM mono WAV safely, recovering truncated data_size==0 headers."""
        raw = wav_path.read_bytes()
        if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise ValueError("Invalid RIFF/WAVE header")
        offset = 12
        sample_rate = 16000
        channels = 1
        bits_per_sample = 16
        data_bytes = b""
        while offset + 8 <= len(raw):
            chunk_id = raw[offset : offset + 4]
            chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
            offset += 8
            if chunk_id == b"fmt " and chunk_size >= 16 and offset + 16 <= len(raw):
                _audio_fmt, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", raw, offset
                )
            elif chunk_id == b"data":
                if chunk_size == 0 or offset + chunk_size > len(raw):
                    data_bytes = raw[offset:]
                else:
                    data_bytes = raw[offset : offset + chunk_size]
                break
            offset += chunk_size
            if chunk_size & 1:
                offset += 1
        if bits_per_sample != 16:
            raise ValueError(f"Unsupported bit depth: {bits_per_sample}")
        if not data_bytes:
            return np.zeros(0, dtype=np.float32), sample_rate
        even = len(data_bytes) & ~1
        samples = np.frombuffer(data_bytes[:even], dtype=np.int16)
        if channels > 1:
            samples = samples[::channels]
        return samples.astype(np.float32) / 32768.0, int(sample_rate or 16000)

    def handle_offline_recording(
        self, meta: dict[str, object], wav_path: Path
    ) -> dict[str, object]:
        """Transcribe an offline PaperColor WAV recording and archive into Obsidian daily note."""
        audio_np, sample_rate = self._load_pcm16_wav_mono(wav_path)
        if audio_np.size == 0:
            return {"ok": False, "error": "empty_audio"}
        duration_sec = audio_np.size / float(sample_rate)
        chunk_samples = max(sample_rate, 28 * sample_rate)
        parts: list[str] = []
        total_stt_ms = 0
        for start in range(0, audio_np.size, chunk_samples):
            seg = audio_np[start : start + chunk_samples]
            if seg.size < sample_rate // 4:
                continue
            seg_text, seg_ms = self.stt.transcribe(seg, sample_rate)
            total_stt_ms += int(seg_ms or 0)
            cleaned = (seg_text or "").strip()
            if cleaned:
                vocab = getattr(self, "vocab", None)
                if vocab is not None:
                    replaced = vocab.apply_local_replacements(cleaned)
                    if isinstance(replaced, str):
                        cleaned = replaced
                parts.append(cleaned)
        transcript = " ".join(parts).strip()
        if not transcript:
            return {"ok": True, "summary": "empty_transcript", "duration_sec": round(duration_sec, 1)}

        raw_marks = meta.get("marks") if isinstance(meta.get("marks"), list) else []
        mark_tags: list[str] = []
        for m in raw_marks:
            try:
                sec = max(0, int(m))
                mark_tags.append(f"[重点 @ {sec // 60:02d}:{sec % 60:02d}]")
            except (TypeError, ValueError):
                continue

        polished = transcript
        if self.brain is not None:
            try:
                prompt = (
                    "你是个人语音笔记整理助手。请把用户的离线录音转写稿整理成简洁清晰的中文 Markdown 笔记："
                    "保留原意和关键数字/人名/待办，去掉口语重复与语气词，不要编造内容。"
                    "如果内容较短（<60字），只输出精简后的正文；较长则先用1句话总结，再用项目符号列出要点。"
                )
                out = self.brain.polish_text(transcript, system_prompt=prompt, timeout=12.0)
                if out and out.strip():
                    polished = out.strip()
            except Exception as exc:
                print(f"[PaperColor] 离线录音润色失败，回退原文: {exc}", flush=True)

        rec_at = str(meta.get("recorded_at") or "").strip()
        header = f"**PaperColor 离线录音**（{rec_at or '时间未知'} · {int(round(duration_sec))}s）"
        if mark_tags:
            header += " " + " ".join(mark_tags)
        note_content = f"{header}\n{polished}"

        note_path, _entry, _created = append_quick_note(
            note_content,
            configured_path=self.settings.obsidian_inbox_path,
            note_format=self.settings.obsidian_note_format,
        )
        synced = self._bump_offline_synced()
        print(
            f"[PaperColor] 离线录音已归档: {note_path} ({duration_sec:.1f}s, stt={total_stt_ms}ms, synced_today={synced})",
            flush=True,
        )
        self._emit_activity(f"已归档离线录音 ({int(round(duration_sec))}s)")
        return {
            "ok": True,
            "summary": polished[:48],
            "note_path": str(note_path),
            "duration_sec": round(duration_sec, 1),
            "synced_today": synced,
        }

    def get_papercolor_digest(self, slot: str = "") -> dict[str, object]:
        """Return compact 3-line daily digest for the PaperColor Bauhaus e-ink card."""
        today = time.strftime("%Y-%m-%d")
        if self._offline_synced_date != today:
            self._offline_synced_date = today
            self._offline_synced_today = 0
        lines: list[str] = []
        note_count = 0
        try:
            _p, content, exists = read_today_notes(
                configured_path=self.settings.obsidian_inbox_path,
                max_chars=4000,
            )
            if exists and content:
                entries = [ln.strip() for ln in content.splitlines() if ln.strip().startswith("- ") or ln.strip().startswith("## ")]
                note_count = len(entries)
        except Exception:
            note_count = 0
        active_rem = len(self.reminders.list_active()) if hasattr(self, "reminders") else 0
        lines.append(f"今日已归档笔记 {note_count} 条")
        if active_rem > 0:
            lines.append(f"进行中提醒 {active_rem} 项")
        else:
            lines.append("当前无待办提醒")
        lines.append(f"离线转写 {self._offline_synced_today} 段 · 在线待命")
        return {
            "slot": slot,
            "lines": lines[:3],
            "synced_today": note_count,
            "offline_synced": self._offline_synced_today,
            "reminder_count": active_rem,
        }

    def get_walkie_snapshot(self) -> dict[str, object]:
        state = self._get_state()
        confirm_info = (
            self.agent.get_pending_confirmation_info() if self.agent is not None else None
        )
        active_reminders = self.reminders.list_active()
        reminder_count = len(active_reminders)
        next_reminder_min: int | None = None
        if active_reminders:
            soonest = min(r.due_ts for r in active_reminders)
            delta_sec = max(0.0, soonest - time.time())
            next_reminder_min = max(1, int((delta_sec + 59) // 60)) if delta_sec > 0 else 0

        due_payload: dict[str, object] | None = None
        with self._reminder_lock:
            due = self._active_due_reminder
            if due is not None and time.monotonic() >= self._active_due_expires_at:
                self._active_due_reminder = None
                due = None
            if due is not None:
                due_payload = {"id": due.id, "time": format_reminder_time(due.due_ts)}

        return build_state_snapshot(
            state=state,
            mode=self.walkie_mode,
            deep_thinking=self._deep_thinking_active,
            confirm=confirm_info,
            reminder_count=reminder_count,
            next_reminder_min=next_reminder_min,
            reminder_due=due_payload,
        )

    def handle_walkie_action(
        self, action: str, payload: dict[str, object] | None = None
    ) -> None:
        act = (action or "").strip().lower()
        print(f"[Walkie] 收到按键动作: {act}", flush=True)
        if act == "wake_toggle":
            self.trigger_wake_toggle()
            return
        if act in ("note_toggle", "note"):
            self._trigger_instant_capture("note")
            return
        if act in ("dictate_toggle", "dictate"):
            self._trigger_instant_capture("dictate")
            return
        if act == "ok":
            cur_state = self._get_state()
            if cur_state in (STATE_NOTE_CAPTURING, STATE_DICTATING, STATE_LISTENING):
                self._force_finish_capture.set()
                return
            with self._reminder_lock:
                has_due = self._active_due_reminder is not None
                if has_due:
                    self._active_due_reminder = None
                    self._active_due_expires_at = 0.0
            if has_due:
                if cur_state == STATE_SPEAKING:
                    self.trigger_interrupt_manual()
                else:
                    self._set_state(STATE_IDLE)
                play_done()
                self._notify_walkie_state()
                return
            if self.agent is not None and self.agent.has_pending_confirmation():
                turn_id = self._begin_thinking_turn()
                self.worker_thread = threading.Thread(
                    target=self._handle_text_utterance,
                    args=("确认", turn_id, 0),
                    daemon=True,
                )
                self.worker_thread.start()
                return
            if cur_state == STATE_IDLE:
                turn_id = self._begin_thinking_turn()
                self.worker_thread = threading.Thread(
                    target=self._perform_injection,
                    args=(turn_id, "", True),
                    daemon=True,
                )
                self.worker_thread.start()
            return
        if act == "del":
            if self.agent is not None and self.agent.has_pending_confirmation():
                self._notify_walkie_result("error", "CANCELLED", 1600)
                turn_id = self._begin_thinking_turn()
                self.worker_thread = threading.Thread(
                    target=self._handle_text_utterance,
                    args=("取消", turn_id, 0),
                    daemon=True,
                )
                self.worker_thread.start()
                return
            with self._reminder_lock:
                has_due = self._active_due_reminder is not None
                if has_due:
                    self._active_due_reminder = None
                    self._active_due_expires_at = 0.0
            if has_due:
                self.trigger_interrupt_manual()
                self._notify_walkie_state()
                return
            if self._get_state() in (
                STATE_SPEAKING,
                STATE_THINKING,
                STATE_LISTENING,
                STATE_DICTATING,
                STATE_NOTE_CAPTURING,
            ):
                self._force_finish_capture.clear()
                self.trigger_interrupt_manual()
                self._notify_walkie_result("error", "CANCELLED", 1200)
                return
            if self._get_state() == STATE_IDLE:
                turn_id = self._begin_thinking_turn()
                self.worker_thread = threading.Thread(
                    target=self._perform_undo,
                    args=(turn_id, False),
                    daemon=True,
                )
                self.worker_thread.start()
            return
        if act == "mute_toggle":
            self.set_muted(not self.muted)
            return
        if act == "mute_on":
            if not self.muted:
                self.set_muted(True)
            return
        if act == "mute_off":
            if self.muted:
                self.set_muted(False)
            return
        if act == "mode_toggle":
            self.walkie_mode = "note" if self.walkie_mode == "chat" else "chat"
            msg = (
                "硬件模式：Obsidian 速记"
                if self.walkie_mode == "note"
                else "硬件模式：对话露西"
            )
            self._emit_activity(msg)
            self._emit_toast(msg)
            self._notify_walkie_state()
            return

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
            if self._pause_capture is not None and self._pause_capture.mode != effective:
                self._pause_capture = None
            if effective != STATE_IDLE:
                self._clear_wake_probe()
                if self._idle_preroll is not None:
                    self._idle_preroll.clear()
            if effective == STATE_SPEAKING:
                self._speaking_started_at = time.monotonic()
                self._barge_speech_streak = 0
                self._barge_preroll.clear()
        self._emit_state(effective, label)

    def _get_state(self) -> str:
        with self.state_lock:
            return self.state

    def _advance_turn_locked(self) -> int:
        self._pause_capture = None
        self._playback_gate.cancel(self._turn_cancel)
        self._turn_id += 1
        self._turn_cancel = threading.Event()
        self._deep_thinking_active = False
        return self._turn_id

    def _next_turn_id(self, expected_turn: int | None = None) -> int | None:
        with self.state_lock:
            if expected_turn is not None and (
                self._turn_id != expected_turn or self._turn_cancel.is_set()
            ):
                return None
            return self._advance_turn_locked()

    def _cancel_for_turn(self, turn_id: int) -> threading.Event:
        with self.state_lock:
            return self._turn_cancel if self._turn_id == turn_id else _CANCELLED_TURN

    def _cancel_current_turn(self) -> None:
        with self.state_lock:
            self._pause_capture = None
            self._playback_gate.cancel(self._turn_cancel)

    def _is_turn_active(self, turn_id: int) -> bool:
        return not self._cancel_for_turn(turn_id).is_set()

    def _set_state_for_turn(self, turn_id: int, new_state: str, label: str | None = None) -> bool:
        with self.state_lock:
            if self._turn_id != turn_id or self._turn_cancel.is_set():
                return False
            if new_state == STATE_IDLE and self.muted:
                self.state = STATE_MUTED
            else:
                self.state = new_state
            effective = self.state
            if self._pause_capture is not None and self._pause_capture.mode != effective:
                self._pause_capture = None
            if effective != STATE_IDLE:
                self._clear_wake_probe()
                if self._idle_preroll is not None:
                    self._idle_preroll.clear()
            if effective == STATE_SPEAKING:
                self._speaking_started_at = time.monotonic()
                self._barge_speech_streak = 0
                self._barge_preroll.clear()
        self._emit_state(effective, label)
        return True

    def _begin_thinking_turn(self, boundary: str = "") -> int:
        with self.state_lock:
            turn_id = self._advance_turn_locked()
            self.state = STATE_THINKING
        self.performance.dispatch(turn_id, boundary)
        self._emit_state(STATE_THINKING)
        return turn_id

    def _use_bidi_ws(self) -> bool:
        return (
            self.tts is not None
            and getattr(self.tts, "supports_bidi_ws", False) is True
            and self.settings.doubao_use_websocket
        )

    def _is_neutts(self) -> bool:
        return self.tts is not None and getattr(self.tts, "provider_name", "") == "neutts"

    def _prewarm_bidi_ws(self) -> None:
        if not self._use_bidi_ws():
            return
        with self._ws_lock:
            if self._prewarmed_ws is not None and self._prewarmed_ws.is_usable():
                return
            if self._prewarmed_ws is not None:
                self._prewarmed_ws.close(wait=False)
            self._prewarmed_ws = self.tts.open_bidi_session()

    def _take_bidi_ws(self, *, max_age: float = 12.0):
        if not self._use_bidi_ws():
            return None
        with self._ws_lock:
            ws = self._prewarmed_ws
            self._prewarmed_ws = None
        if ws is not None and ws.is_usable(max_age=max_age):
            return ws
        if ws is not None:
            ws.close(wait=False)
        return self.tts.open_bidi_session()

    def _discard_bidi_ws(self) -> None:
        with self._ws_lock:
            ws = self._prewarmed_ws
            self._prewarmed_ws = None
        if ws is not None:
            ws.close()

    def _warmup_connections(self) -> None:
        if self.brain is not None:
            threading.Thread(target=self.brain.warmup, daemon=True).start()
        if self.tts is not None:
            threading.Thread(target=self.tts.warmup, daemon=True).start()
        self._prewarm_bidi_ws()

    def _drain_audio_queue(self) -> None:
        self._discard_pause_capture()
        if self.audio_io is not None:
            self.audio_io.drain_mic_queue()

    def _wait_and_chime_before_listen(self, turn_id: int, guard_sec: float = 0.25, *, chime: bool = True) -> bool:
        """Wait a brief acoustic guard and optionally play the soft rising mic-ready chime
        before draining the mic queue and opening listening/dictation/note capture.
        """
        if chime and self.ready_tone_enabled and self.audio_io is not None:
            pre_gap = 0.06 if self.aec_active else 0.10
            time.sleep(pre_gap)
            if self.stop_event.is_set() or not self._is_turn_active(turn_id):
                return False
            interrupted = play_ready_tone(
                self._output_audio_io(turn_id, local_only=True),
                cancel_event=self._cancel_for_turn(turn_id),
                sample_rate=self.settings.tts_sample_rate,
            )
            if interrupted or self.stop_event.is_set() or not self._is_turn_active(turn_id):
                return False
            post_settle = 0.04 if self.aec_active else 0.08
            time.sleep(post_settle)
        else:
            effective_guard = 0.12 if self.aec_active else guard_sec
            time.sleep(effective_guard)
        return not self.stop_event.is_set() and self._is_turn_active(turn_id)

    def _enter_followup_after_guard(self, turn_id: int, guard_sec: float = 0.25, *, chime: bool = True) -> None:
        if self._is_remote_turn(turn_id):
            if not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._set_state_for_turn(turn_id, STATE_IDLE)
            return
        if self.muted:
            if not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._set_state_for_turn(turn_id, STATE_MUTED)
            return
        if self._wait_and_chime_before_listen(turn_id, guard_sec=guard_sec, chime=chime):
            if self.muted:
                self._set_state_for_turn(turn_id, STATE_MUTED)
            else:
                self._drain_audio_queue()
                self._start_listening(followup=True, expected_turn=turn_id)

    def _attach_audio_observers(self) -> None:
        self.audio_io.performance = self.performance
        if self.settings.pause_shadow_enabled:
            self.audio_io.track_mic_spans(_BARGE_PREROLL_CHUNKS)

    def _discard_pause_capture(self) -> None:
        if self._pause_capture is not None:
            with self.state_lock:
                self._pause_capture = None

    def _start_pause_capture(self, turn_id: int, mode: str) -> None:
        if self.settings.pause_shadow_enabled:
            with self.state_lock:
                if turn_id == self._turn_id and not self._turn_cancel.is_set():
                    try:
                        self._pause_capture = PauseCapture(turn_id, mode, self.settings.sample_rate)
                    except Exception:
                        self._pause_capture = None

    def current_pause_candidate(self) -> PauseCandidate | None:
        """Read the current advisory snapshot; consumers must recheck identity after work."""
        with self.state_lock:
            capture = self._pause_capture
            if (
                capture is not None and self.state == capture.mode and not self.muted
                and not self._force_finish_capture.is_set()
            ):
                return capture.candidate
            return None

    def _accept_capture_audio(
        self, chunk: np.ndarray, vad: UtteranceCollector, timeout: float,
        mode: str, *, preroll_turn: int | None = None,
    ) -> tuple[str, np.ndarray | None]:
        capture = self._pause_capture
        status, audio = vad.accept_chunk(chunk, initial_timeout=timeout)
        if capture is not None:
            with self.state_lock:
                if self._pause_capture is capture and capture.mode == mode and (
                    self.state == mode if preroll_turn is None else capture.turn == preroll_turn
                ):
                    if status != "listening":
                        self._pause_capture = None
                    else:
                        try:
                            capture.observe(chunk, self.audio_io.mic_span(chunk), vad.saw_speech)
                        except Exception:
                            # Ignore the observer for this turn; leave authoritative audio intact.
                            self._pause_capture = None
        return status, audio

    def _clear_held_listen(self) -> None:
        self._held_listen_audio = None
        self._held_listen_text = ""
        self._held_listen_stt_ms = 0
        self._held_listen_extensions = 0

    def _clear_wake_probe(self) -> None:
        self._wake_probe_chunks = None
        self._wake_probe_pre_chunks = None
        self._wake_probe_checked = 0
        self._wake_probe_first_speech = False
        self._wake_probe_post_speech = 0
        self._wake_probe_max_rms = 0.0

    def _process_listening_segment(
        self,
        utterance: np.ndarray,
        *,
        mode: str = STATE_LISTENING,
    ) -> tuple[str, str, int, np.ndarray | None]:
        """Classify a VAD-ended segment and optionally hold open mid-clause pauses."""
        if self._held_listen_audio:
            spacer = np.zeros(int(self.settings.sample_rate * 0.15), dtype=np.float32)
            combined = np.concatenate([*self._held_listen_audio, spacer, utterance])
        else:
            combined = utterance

        if not self.settings.semantic_pause_hold_enabled or self._held_listen_extensions >= 2:
            self._clear_held_listen()
            return ("fallback_audio", "", 0, combined)

        text, stt_ms = self.stt.transcribe(combined, self.settings.sample_rate)
        cleaned = strip_wake_prefix(text)
        pending_confirm = (
            mode == STATE_LISTENING
            and self.agent is not None
            and self.agent.has_pending_confirmation()
        )
        if cleaned and should_hold_pause(
            cleaned,
            mode=STATE_LISTENING,
            confirmation_pending=pending_confirm,
        ):
            self._held_listen_audio = [combined]
            self._held_listen_text = cleaned
            self._held_listen_stt_ms = stt_ms
            self._held_listen_extensions += 1
            self.vad.reset()
            return ("hold", cleaned, stt_ms, combined)

        self._clear_held_listen()
        if not cleaned:
            return ("empty", "", stt_ms, None)
        return ("dispatch", cleaned, stt_ms, combined)

    def _step_wake_probe(self, chunk: np.ndarray) -> str:
        """Probe 200-400ms after KWS trigger using fast VAD to detect one-breath continuation."""
        if self._wake_probe_chunks is None:
            return "play_cue"
        self._wake_probe_chunks.append(chunk)
        self._wake_probe_checked += 1
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        self._wake_probe_max_rms = max(self._wake_probe_max_rms, rms)
        probe_vad = self.wake_probe_vad if self.wake_probe_vad is not None else self.barge_vad
        is_speech = rms >= 0.003 and probe_vad.is_speech_chunk(chunk)
        checked = self._wake_probe_checked

        if checked >= 2 and is_speech:
            self._wake_probe_post_speech += 1

        if checked >= 2 and self._wake_probe_post_speech >= 1:
            preroll = list(self._wake_probe_pre_chunks or []) + list(self._wake_probe_chunks)
            elapsed_ms = checked * 100
            peak_rms = self._wake_probe_max_rms
            self._clear_wake_probe()
            print(
                f"[Wake:Probe] 检测到一口气连说 ({elapsed_ms}ms, rms={peak_rms:.3f})，跳过提示音直接收音",
                flush=True,
            )
            self._start_listening(followup=False, preroll=preroll, from_one_breath=True)
            return "one_breath"

        if checked >= 4:
            elapsed_ms = checked * 100
            peak_rms = self._wake_probe_max_rms
            self._clear_wake_probe()
            print(
                f"[Wake:Probe] 未检测到连说 ({elapsed_ms}ms, rms={peak_rms:.3f})，播报唤醒提示音",
                flush=True,
            )
            self._begin_cue_turn("wake", "listen")
            return "play_cue"

        return "probing"

    def _start_listening(
        self,
        followup: bool = False,
        preroll: list[np.ndarray] | None = None,
        *,
        expected_turn: int | None = None,
        from_one_breath: bool = False,
    ) -> None:
        turn_id = self._next_turn_id(expected_turn)
        if turn_id is None:
            return
        self.performance.begin("followup" if followup else "listen", turn_id)
        self._clear_held_listen()
        self._listening_from_one_breath = from_one_breath
        self._force_finish_capture.clear()
        self.followup_mode = followup
        self.wake.reset()
        self.vad.reset()
        self.barge_vad.reset()
        self._barge_speech_streak = 0
        self._start_pause_capture(turn_id, STATE_LISTENING)
        if preroll:
            for chunk in preroll:
                self._accept_capture_audio(
                    chunk, self.vad, self.settings.initial_listen_timeout,
                    STATE_LISTENING, preroll_turn=turn_id,
                )
        self.performance.event("mic_ready")
        if not self._set_state_for_turn(
            turn_id,
            STATE_LISTENING,
            f"追问中…（{self.settings.followup_seconds:.0f}秒内可直接说）" if followup else None,
        ):
            return
        if followup:
            self._prewarm_bidi_ws()
            print(f"[State] 追问窗口已开启（{self.settings.followup_seconds:.0f}秒内可直接继续说）...")
        elif preroll:
            print("[State] 直接插话 -> 正在继续听你说...")
        else:
            print("[State] 正在听你说...")

    @perf.worker(0)
    def _play_cue(
        self,
        turn_id: int,
        cue_key: str,
        next_mode: str | None = None,
    ) -> bool:
        """Play a pre-recorded Xiaohe 3.0 voice cue with zero token cost.
        Optionally enters 'listen' / 'dictate' / 'note' mode once playback finishes.
        """
        cancel = self._cancel_for_turn(turn_id)
        if cancel.is_set():
            return True
        self._pending_listen_mode = next_mode or "listen"
        label = self.cues.cue_text(cue_key) or None
        if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
            self._pending_listen_mode = "listen"
            return True
        if label:
            self._emit_state(STATE_SPEAKING, label)

        fallback = play_wake if next_mode else play_done
        out_io = self._output_audio_io(turn_id)
        played, interrupted = self.cues.play(
            cue_key,
            out_io,
            cancel_event=cancel,
            fallback_fn=fallback,
        )
        if played and label:
            print(f"[Cue:{cue_key}] {label}", flush=True)

        if next_mode and not interrupted and not self.stop_event.is_set() and self._is_turn_active(turn_id):
            if self._wait_and_chime_before_listen(turn_id, guard_sec=0.22):
                self._pending_listen_mode = "listen"
                self._drain_audio_queue()
                if next_mode == "note":
                    self._start_note_capturing(expected_turn=turn_id)
                elif next_mode == "dictate":
                    self._start_dictating(expected_turn=turn_id)
                else:
                    self._start_listening(followup=False, expected_turn=turn_id)
        elif self._is_turn_active(turn_id):
            self._pending_listen_mode = "listen"
        return interrupted

    def _start_dictating(self, preroll: list[np.ndarray] | None = None, *, expected_turn: int | None = None) -> None:
        turn_id = self._next_turn_id(expected_turn)
        if turn_id is None:
            return
        self.performance.begin("dictate", turn_id)
        self._clear_held_listen()
        self._listening_from_one_breath = False
        self._force_finish_capture.clear()
        self.followup_mode = False
        self.wake.reset()
        self.dictate_vad.reset()
        self.barge_vad.reset()
        self._barge_speech_streak = 0
        self._start_pause_capture(turn_id, STATE_DICTATING)
        if preroll:
            for chunk in preroll:
                self._accept_capture_audio(
                    chunk, self.dictate_vad, 10.0, STATE_DICTATING, preroll_turn=turn_id,
                )
        self.performance.event("mic_ready")
        if not self._set_state_for_turn(turn_id, STATE_DICTATING):
            return
        print("[State] 语音输入模式已开启，请说话（说完自动粘贴；结尾说“并发送”可直接发送）...")
        self._emit_activity("等待语音输入…")

    def _start_note_capturing(self, preroll: list[np.ndarray] | None = None, *, expected_turn: int | None = None) -> None:
        turn_id = self._next_turn_id(expected_turn)
        if turn_id is None:
            return
        self.performance.begin("note", turn_id)
        self._clear_held_listen()
        self._listening_from_one_breath = False
        self._force_finish_capture.clear()
        self.followup_mode = False
        self.wake.reset()
        self.dictate_vad.reset()
        self.barge_vad.reset()
        self._barge_speech_streak = 0
        self._start_pause_capture(turn_id, STATE_NOTE_CAPTURING)
        if preroll:
            for chunk in preroll:
                self._accept_capture_audio(
                    chunk, self.dictate_vad, 10.0, STATE_NOTE_CAPTURING, preroll_turn=turn_id,
                )
        self.performance.event("mic_ready")
        if not self._set_state_for_turn(turn_id, STATE_NOTE_CAPTURING):
            return
        print("[State] 语音速记模式已开启，请说话（说完自动写入 Obsidian 速记文件）...")
        self._emit_activity("等待语音速记…")

    def _trigger_barge_in(
        self,
        reason: str,
        start_listen: bool = True,
        play_chime: bool = True,
        preroll: list[np.ndarray] | None = None,
    ) -> None:
        if self._on_demand_panel_speech:
            self._on_demand_panel_speech = False
            start_listen = False
            play_chime = False
        target_mode = self._pending_listen_mode
        self._pending_listen_mode = "listen"
        self._clear_held_listen()
        self._listening_from_one_breath = False
        prev_state = self._get_state()
        print(f"[Interrupt] {reason} -> 立即打断播报")
        interrupted_capture = self.performance.interrupt()
        interrupt_turn = self._next_turn_id()
        keep_pending_confirm = (
            start_listen
            and target_mode == "listen"
            and prev_state == STATE_SPEAKING
            and self.agent is not None
            and self.agent.has_pending_confirmation()
        )
        if self.agent is not None and not keep_pending_confirm:
            self.agent.discard_pending_confirmation()
        if interrupted_capture is not None:
            interrupted_capture.mark("stop_return")
            interrupted_capture.finish("cancelled")
        if start_listen and play_chime:
            play_wake()
        self.wake.reset()
        if not start_listen or play_chime:
            self._drain_audio_queue()
        if start_listen:
            if target_mode == "note":
                self._start_note_capturing(preroll=preroll, expected_turn=interrupt_turn)
            elif target_mode == "dictate":
                self._start_dictating(preroll=preroll, expected_turn=interrupt_turn)
            else:
                self._start_listening(followup=False, preroll=preroll, expected_turn=interrupt_turn)
        else:
            self._set_state_for_turn(interrupt_turn, STATE_IDLE)

    def _handle_speaking_audio(self, chunk: np.ndarray) -> None:
        if self._on_demand_panel_speech:
            # On-demand panel reading must never jump into voice listening/followup on coughs or typing.
            return
        self._barge_preroll.append(chunk)
        hit = self.wake.accept_chunk(chunk)
        if hit:
            self._trigger_barge_in(f"检测到唤醒词 {hit}")
            return
        if not (
            self.aec_active
            and self.direct_barge_in_enabled
            and time.monotonic() - self._speaking_started_at >= 0.35
        ):
            return
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        is_speech = rms >= self.settings.barge_in_min_rms and self.barge_vad.is_speech_chunk(chunk)
        self._barge_speech_streak = self._barge_speech_streak + 1 if is_speech else 0
        if self._barge_speech_streak >= 3:
            self._trigger_barge_in(
                f"免唤醒直接插话 (rms={rms:.3f})",
                start_listen=True,
                play_chime=False,
                preroll=list(self._barge_preroll),
            )

    def _speak_notice(self, turn_id: int, text: str) -> None:
        if self.tts is None:
            print(f"[Reply] {text}")
            return
        cancel = self._cancel_for_turn(turn_id)
        if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
            return
        out_io = self._output_audio_io(turn_id)
        self.tts.speak_stream([text], cancel, audio_io=out_io)

    @perf.worker(0)
    def _perform_injection(
        self,
        turn_id: int,
        body: str,
        auto_send: bool,
        from_dictate: bool = False,
    ) -> None:
        if not self._is_turn_active(turn_id):
            return
        if not body and auto_send:
            ok, reason = press_send_key(use_cmd_enter=self.use_cmd_enter)
            if ok:
                self.last_injection.mark_sent()
                if self.brain is not None:
                    self.brain.append_user_message("发送")
                    self.brain.append_assistant_text("已触发发送。")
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

        app_name = get_frontmost_app_name()
        needs_llm_polish = (
            self.dictation_polish_enabled
            and self.brain is not None
            and self.polisher.count_content_chars(body) >= self.settings.dictation_polish_min_chars
        )
        if needs_llm_polish and not _is_silent_turn():
            self._emit_state(STATE_THINKING, "正在润色文本…")
        final_body, meta = self.polisher.polish(
            body,
            app_name=app_name,
            enabled=self.dictation_polish_enabled,
        )
        if not self._is_turn_active(turn_id):
            return
        if meta.get("used_llm") or final_body != body.strip():
            print(
                f"[Polish | app={app_name or 'unknown'} | scene={meta.get('scene')} | "
                f"llm={meta.get('used_llm')} | {meta.get('ms')}ms] {body!r} -> {final_body!r}"
            )
        if meta.get("used_llm") and final_body and final_body != body.strip():
            try:
                base_src = str(meta.get("local_text") or body)
                added = self.vocab_learner.record_polish_diff(base_src, final_body, vocab=self.vocab)
                if added:
                    print(f"[VocabLearn] 新增 {added} 条候选词对")
            except Exception:
                pass
        ok, reason = perf.action(
            paste_text_and_maybe_send,
            final_body,
            send=auto_send,
            use_cmd_enter=self.use_cmd_enter,
            cancelled=self._cancel_for_turn(turn_id).is_set,
        )
        if not self._is_turn_active(turn_id):
            return
        if ok:
            self.last_injection.record(
                app_name=app_name,
                raw_text=body,
                final_text=final_body,
                sent=auto_send,
            )
            if self.brain is not None:
                self.brain.append_user_message(
                    f"语音输入{'并发送' if auto_send else ''}：{final_body}"
                )
                self.brain.append_assistant_text(
                    "已经输入并发送了。" if auto_send else "已经输好了。"
                )
            snippet = final_body if len(final_body) <= 22 else final_body[:22] + "…"
            if auto_send:
                print(f"[Input] 已输入并发送: {final_body}")
                self._emit_activity(f"已发送：{snippet}")
                self._emit_toast("已输入并发送")
                self._notify_walkie_result("ok", "SENT", 1800)
                interrupted = self._play_cue(turn_id, "dictate_sent")
                if not interrupted and self._is_turn_active(turn_id):
                    self._set_state_for_turn(turn_id, STATE_IDLE)
            else:
                print(f"[Input] 已输入: {final_body}（8秒内可说“发送”或“撤回”）")
                self._emit_activity(f"已输入：{snippet}")
                self._emit_toast("已输入（说“发送”发出，“撤回”撤销）")
                self._notify_walkie_result("ok", "TYPED", 1800)
                interrupted = self._play_cue(turn_id, "dictate_done")
                if not interrupted and self._is_turn_active(turn_id):
                    if from_dictate or not self.muted:
                        self._enter_followup_after_guard(turn_id, guard_sec=0.25)
                    else:
                        self._set_state_for_turn(turn_id, STATE_IDLE)
        elif reason == "accessibility_required":
            print("[Input] 缺少辅助功能权限，已打开系统设置。")
            self._emit_activity("需要开启辅助功能权限")
            self._emit_toast("需要开启辅助功能权限")
            self._notify_walkie_result("error", "NOT TYPED", 1800)
            self._speak_notice(
                turn_id,
                "请先在系统设置里开启辅助功能权限，再试一次语音输入。",
            )
            self._set_state_for_turn(turn_id, STATE_IDLE)
        else:
            print(f"[Input] 输入失败: {reason}")
            self._emit_activity(f"输入失败: {reason}")
            self._notify_walkie_result("error", "NOT TYPED", 1800)
            play_sleep()
            self._set_state_for_turn(turn_id, STATE_IDLE)

    @perf.worker(0)
    def _perform_undo(self, turn_id: int, redictate: bool = False) -> None:
        if not self._is_turn_active(turn_id):
            return
        current_app = get_frontmost_app_name()
        allowed, guard_reason, _rec = self.last_injection.check_undo(current_app)
        if not allowed:
            messages = {
                "already_sent": ("已发送，无法撤回", "刚才那段已经发出去了，没法撤回哦。"),
                "terminal_unsupported": ("终端不支持撤回", "终端窗口不支持撤回，请手动删掉。"),
                "app_changed": ("已切换窗口，取消撤回", "你已经切换了窗口，为了安全就不帮你撤回了。"),
            }
            toast, speech = messages.get(
                guard_reason,
                ("没有可撤回的输入", "现在没有可以撤回的语音输入。"),
            )
            print(f"[Input] 拒绝撤回 ({guard_reason}, current_app={current_app!r})")
            if self.brain is not None:
                self.brain.append_user_message("撤回重说" if redictate else "撤回上次输入")
                self.brain.append_assistant_text(speech)
            self._emit_activity(toast)
            self._emit_toast(toast)
            self._notify_walkie_result("error", "BLOCKED", 1800)
            if self.tts is not None:
                self._speak_notice(turn_id, speech)
            else:
                play_sleep()
            self._set_state_for_turn(turn_id, STATE_IDLE)
            return

        if not self._is_turn_active(turn_id):
            return
        ok, reason = press_undo_key()
        if not self._is_turn_active(turn_id):
            return
        if ok:
            undone_rec = self.last_injection.consume_undo()
            if self.brain is not None:
                user_msg = "撤回重说" if redictate else "撤回上次输入"
                if undone_rec and undone_rec.final_text:
                    suffix = "，并已进入重新输入模式。" if redictate else "。"
                    assistant_msg = f"已撤回刚才输入的「{undone_rec.final_text}」{suffix}"
                else:
                    assistant_msg = "已撤回上次输入，并已进入重新输入模式。" if redictate else "已撤回上次输入。"
                self.brain.append_user_message(user_msg)
                self.brain.append_assistant_text(assistant_msg)
            if redictate:
                print("[Input] 已撤回上次输入，进入重新语音输入")
                self._emit_activity("已撤回，请重新说…")
                self._emit_toast("已撤回，请重新说")
                self._play_cue(turn_id, "dictate_ready", next_mode="dictate")
            else:
                print("[Input] 已撤回上次输入")
                self._emit_activity("已撤回上次输入")
                self._emit_toast("已撤回上次输入")
                self._notify_walkie_result("ok", "UNDONE", 1800)
                interrupted = self._play_cue(turn_id, "dictate_undone")
                if not interrupted and self._is_turn_active(turn_id):
                    if not self.muted:
                        self._enter_followup_after_guard(turn_id, guard_sec=0.25)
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
            print(f"[Input] 撤回失败: {reason}")
            self._emit_activity(f"撤回失败: {reason}")
            self._emit_toast("撤回失败")
            self._notify_walkie_result("error", "BLOCKED", 1800)
            play_sleep()
            self._set_state_for_turn(turn_id, STATE_IDLE)

    def _get_fresh_selection(self, max_age_sec: float = 180.0) -> dict[str, str] | None:
        if self._last_selection is None:
            return None
        if (time.monotonic() - self._last_selection_ts) > max_age_sec:
            return None
        return self._last_selection

    def _get_fresh_archived_web(self, max_age_sec: float = 300.0) -> dict[str, str] | None:
        if self._last_archived_web is None:
            return None
        if (time.monotonic() - self._last_archived_web_ts) > max_age_sec:
            return None
        return self._last_archived_web

    def _tool_archive_webpage(
        self,
        url: str = "",
        tags: list[str] | None = None,
        output_dir: str = "",
        update: bool = False,
    ) -> dict[str, object]:
        target_url = (url or "").strip()
        if not target_url:
            panel_ctx = getattr(_turn_audio_ctx, "panel_context", None)
            if panel_ctx is not None and panel_ctx.active_url():
                target_url = panel_ctx.active_url()
        if not target_url:
            return {"ok": False, "error_code": "MISSING_URL", "error": "未提供网址且当前无活动网页上下文。"}
        target_dir = (output_dir or "").strip() or self.settings.w2k_output_dir
        res = run_w2k_collect(
            url=target_url,
            output_dir=target_dir,
            tags=tags,
            update=update,
            w2k_cli_path=self.settings.w2k_cli_path,
            proxy_url=self.settings.web_proxy_url,
            project_root=self.settings.project_root,
            allowed_base_dir=self.settings.w2k_output_dir,
        )
        if res.get("ok"):
            self._last_archived_web = {
                "url": str(res.get("url", target_url)),
                "title": str(res.get("title", "")),
                "filename": str(res.get("filename", "")),
                "file_path": str(res.get("file_path", "")),
                "wikilink": str(res.get("wikilink", "")),
                "action": str(res.get("action", "")),
            }
            self._last_archived_web_ts = time.monotonic()
            print(
                f"[Tool:archive_webpage] {res.get('action')} -> {res.get('file_path')}",
                flush=True,
            )
            self._emit_activity(f"已归档网页：{res.get('filename')}")
            self._emit_toast("已归档到剪藏目录" if not res.get("deduplicated") else "网页已存在（已去重）")
            if not _is_silent_turn():
                play_done()
        else:
            print(f"[Tool:archive_webpage] 失败: {res.get('error_code')} {res.get('error')}", flush=True)
            self._emit_activity(f"归档失败：{res.get('error_code', 'error')}")
            if not _is_silent_turn():
                play_sleep()
        return res

    def _tool_save_note_rich(self, args: dict[str, object]) -> dict[str, object]:
        raw_content = str(args.get("content", "")).strip()
        raw_quote = str(args.get("quote", "")).strip()
        orig_quote_len = len(raw_quote)
        use_last_sel = bool(args.get("use_last_selection", False))
        include_sel_src = bool(args.get("include_selection_source", False))
        source_title = str(args.get("source_title", "")).strip()
        source_url = str(args.get("source_url", "")).strip()
        source_app = str(args.get("source_app", "")).strip()
        raw_tags = args.get("tags")
        tags = [str(t).strip() for t in raw_tags] if isinstance(raw_tags, list) else []

        cleaned_content = self.vocab.apply_local_replacements(strip_note_command_tail(raw_content)) if raw_content else ""
        # Link newly archived webpage strictly when URL matches (or active page matches without unrelated selection).
        def _norm_url(u: str) -> str:
            return (u or "").strip().split("#", 1)[0].rstrip("/").lower()

        archived = self._get_fresh_archived_web()
        if archived is not None:
            panel_ctx = getattr(_turn_audio_ctx, "panel_context", None)
            active_page_url = panel_ctx.active_url() if panel_ctx is not None else ""
            has_sel = bool(use_last_sel or raw_quote or (panel_ctx is not None and panel_ctx.active_selection()))
            arch_norm = _norm_url(archived.get("url", ""))
            url_matches = bool(arch_norm and source_url and _norm_url(source_url) == arch_norm)
            page_matches = bool(
                arch_norm and include_sel_src and not has_sel
                and (not active_page_url or _norm_url(active_page_url) == arch_norm)
            )
            if url_matches or page_matches:
                wl = archived.get("wikilink", "")
                if wl and wl not in cleaned_content:
                    cleaned_content = f"{cleaned_content}\n\n关联原文：{wl}".strip()
                source_title = source_title or archived.get("title", "")
                source_url = source_url or archived.get("url", "")
        if use_last_sel:
            sel = self._get_fresh_selection()
            if sel is None or not sel.get("text"):
                return {"ok": False, "error": "no_cached_selection_call_read_selection_first"}
            raw_quote = sel["text"]
            source_title = source_title or sel.get("page_title") or sel.get("window_title") or ""
            source_url = source_url or sel.get("url") or ""
            source_app = source_app or sel.get("app_name") or ""
        elif include_sel_src:
            sel = self._get_fresh_selection()
            if sel is not None:
                source_title = source_title or sel.get("page_title") or sel.get("window_title") or ""
                source_url = source_url or sel.get("url") or ""
                source_app = source_app or sel.get("app_name") or ""

        final_text = format_note_body(
            cleaned_content,
            quote=raw_quote,
            source_title=source_title,
            source_url=source_url,
            source_app=source_app,
            tags=tags,
        )
        if not final_text:
            return {"ok": False, "error": "empty_note_content"}

        if tool_turn_cancelled():
            return {"ok": False, "error": "turn_cancelled"}
        path, entry, is_custom = perf.action(
            append_quick_note,
            final_text,
            configured_path=self.settings.obsidian_inbox_path,
            note_format=self.settings.obsidian_note_format,
        )
        self.last_note.record(
            path=path,
            entry=entry,
            note_format=self.settings.obsidian_note_format,
            preview=cleaned_content or raw_quote or final_text,
        )
        has_source = bool(source_title or source_url or source_app)
        toast_label = (
            "已摘录到 Obsidian" if (use_last_sel or raw_quote) and is_custom
            else ("已速记到 Obsidian" if is_custom else "已写入 HeyNote-Inbox.md")
        )
        snippet_src = cleaned_content or raw_quote or final_text
        snippet = snippet_src if len(snippet_src) <= 22 else snippet_src[:22] + "…"
        dropped_info = f", dropped_quote={orig_quote_len}" if (use_last_sel and orig_quote_len > 0) else ""
        print(
            f"[Tool:save_note] 已写入 {path} ({len(final_text)} chars, src={has_source}, zero_copy={use_last_sel}{dropped_info})",
            flush=True,
        )
        self._emit_activity(f"已写入：{snippet}")
        self._emit_toast(toast_label)
        self._notify_walkie_result("ok", "NOTE SAVED", 2500)
        if not _is_silent_turn():
            play_done()
        return {
            "ok": True,
            "file": path.name,
            "path": str(path),
            "saved_chars": len(final_text),
            "zero_copy_selection": use_last_sel,
            "has_source": has_source,
            "tags": tags,
            "saved_content": final_text[:300] + ("…" if len(final_text) > 300 else ""),
        }

    def _tool_save_note(self, content: str) -> dict[str, object]:
        return self._tool_save_note_rich({"content": content})

    def _tool_modify_last_note(self, action: str, content: str, tags: list[str]) -> dict[str, object]:
        cleaned = (
            self.vocab.apply_local_replacements(strip_note_command_tail(content))
            if content and action in ("append", "replace")
            else content
        )
        res = self.last_note.modify_last(action, content=cleaned, tags=tags)
        if res.get("ok"):
            labels = {
                "append": "已补充批注",
                "add_tags": "已补充标签",
                "replace": "已更新刚才的笔记",
                "delete": "已删掉刚才的笔记",
            }
            label = labels.get(action, "已更新笔记")
            print(f"[Tool:modify_last_note] {action} -> {res.get('file')}", flush=True)
            self._emit_activity(label)
            self._emit_toast(label)
            if not _is_silent_turn():
                play_done()
        else:
            print(f"[Tool:modify_last_note] {action} 拒绝: {res}", flush=True)
            if not _is_silent_turn():
                play_sleep()
        return res

    def _tool_read_today_notes(self) -> dict[str, object]:
        path, text, exists = read_today_notes(
            configured_path=self.settings.obsidian_inbox_path,
            max_chars=2500,
        )
        print(f"[Tool:read_today_notes] file={path.name} exists={exists} chars={len(text)}", flush=True)
        return {
            "ok": True,
            "file": path.name,
            "exists": exists,
            "content": text,
        }

    def _tool_open_app(self, app_name: str) -> dict[str, object]:
        ok = execute_open_app(app_name)
        if ok:
            print(f"[Tool:open_app] 已打开 {app_name}", flush=True)
            self._emit_activity(f"已打开 {app_name}")
            self._emit_toast(f"已打开 {app_name}")
            if not _is_silent_turn():
                play_done()
            return {"ok": True, "app": app_name}
        print(f"[Tool:open_app] 打开 {app_name} 失败", flush=True)
        self._emit_activity(f"打开 {app_name} 失败")
        if not _is_silent_turn():
            play_sleep()
        return {"ok": False, "app": app_name, "error": "open_failed"}

    def _tool_read_selection(self) -> dict[str, object]:
        panel_ctx = getattr(_turn_audio_ctx, "panel_context", None)
        if panel_ctx is not None and panel_ctx.active_selection():
            raw_text = panel_ctx.active_selection()
            cached = {
                "text": raw_text[:6000],
                "app_name": panel_ctx.app_name,
                "window_title": panel_ctx.window_title,
                "url": panel_ctx.active_url(),
                "page_title": panel_ctx.active_page_title(),
                "selection_source": panel_ctx.selection_source or "ax",
            }
            self._last_selection = cached
            self._last_selection_ts = time.monotonic()
            clipped = raw_text[:3000]
            return {
                "ok": True,
                "text": clipped,
                "char_count": len(raw_text),
                "app_name": cached["app_name"],
                "window_title": cached["window_title"],
                "url": cached["url"],
                "page_title": cached["page_title"],
                "selection_source": cached["selection_source"],
            }
        ctx, reason = read_selection_with_context()
        if reason == "accessibility_required":
            self._emit_activity("需要开启辅助功能权限")
            self._emit_toast("需要开启辅助功能权限")
            return {"ok": False, "reason": "accessibility_required"}
        if ctx is None or not ctx.get("text"):
            app_name = ctx.get("app_name", "") if isinstance(ctx, dict) else ""
            self._emit_activity("未检测到选中文本")
            self._emit_toast("未检测到选中文本")
            return {"ok": False, "reason": "empty_selection", "app_name": app_name}
        raw_text = ctx["text"]
        clipped = raw_text[:3000]
        cached = dict(ctx)
        cached["text"] = raw_text[:6000]
        self._last_selection = cached
        self._last_selection_ts = time.monotonic()
        print(
            f"[Tool:read_selection] 读取 {len(raw_text)} chars "
            f"app={cached.get('app_name')!r} url={cached.get('url')!r}",
            flush=True,
        )
        self._emit_activity(f"划词：{clipped[:18]}{'…' if len(clipped) > 18 else ''}")
        return {
            "ok": True,
            "text": clipped,
            "char_count": len(raw_text),
            "app_name": cached.get("app_name", ""),
            "window_title": cached.get("window_title", ""),
            "url": cached.get("url", ""),
            "page_title": cached.get("page_title", ""),
        }

    def _tool_type_text(self, text: str, send: bool) -> dict[str, object]:
        app_name = get_frontmost_app_name()
        needs_llm_polish = (
            self.dictation_polish_enabled
            and self.brain is not None
            and self.polisher.count_content_chars(text) >= self.settings.dictation_polish_min_chars
        )
        if needs_llm_polish and not _is_silent_turn():
            self._emit_state(STATE_THINKING, "正在润色文本…")
        final_body, meta = self.polisher.polish(
            text,
            app_name=app_name,
            enabled=self.dictation_polish_enabled,
        )
        if meta.get("used_llm") and final_body and final_body != text.strip():
            try:
                base_src = str(meta.get("local_text") or text)
                self.vocab_learner.record_polish_diff(base_src, final_body, vocab=self.vocab)
            except Exception:
                pass
        if tool_turn_cancelled():
            return {"ok": False, "error": "turn_cancelled"}
        ok, reason = perf.action(
            paste_text_and_maybe_send,
            final_body,
            send=send,
            use_cmd_enter=self.use_cmd_enter,
            cancelled=tool_turn_cancelled,
        )
        if tool_turn_cancelled():
            return {"ok": False, "error": "turn_cancelled"}
        if ok:
            self.last_injection.record(
                app_name=app_name,
                raw_text=text,
                final_text=final_body,
                sent=send,
            )
            snippet = final_body if len(final_body) <= 22 else final_body[:22] + "…"
            print(f"[Tool:type_text] 已输入(send={send}): {final_body}", flush=True)
            self._emit_activity(f"已{'发送' if send else '输入'}：{snippet}")
            self._emit_toast("已输入并发送" if send else "已输入（说“发送”发出，“撤回”撤销）")
            return {"ok": True, "typed": final_body, "sent": send}
        self._emit_activity("需要开启辅助功能权限" if reason == "accessibility_required" else f"输入失败: {reason}")
        self._emit_toast("需要开启辅助功能权限" if reason == "accessibility_required" else "输入失败")
        if not _is_silent_turn():
            play_sleep()
        return {"ok": False, "reason": reason}

    def _tool_press_send(self) -> dict[str, object]:
        ok, reason = press_send_key(use_cmd_enter=self.use_cmd_enter)
        if ok:
            self.last_injection.mark_sent()
            print("[Tool:press_send] 已触发发送", flush=True)
            self._emit_activity("已点击发送")
            self._emit_toast("已点击发送")
            return {"ok": True}
        self._emit_activity("需要开启辅助功能权限" if reason == "accessibility_required" else f"发送失败: {reason}")
        self._emit_toast("需要开启辅助功能权限" if reason == "accessibility_required" else "发送失败")
        if not _is_silent_turn():
            play_sleep()
        return {"ok": False, "reason": reason}

    def _tool_undo_last_input(self) -> dict[str, object]:
        current_app = get_frontmost_app_name()
        allowed, guard_reason, rec = self.last_injection.check_undo(current_app)
        if not allowed:
            messages = {
                "already_sent": ("已发送，无法撤回", "刚才那段已经发出去了，没法撤回哦。"),
                "terminal_unsupported": ("终端不支持撤回", "终端窗口不支持撤回，请手动删掉。"),
                "app_changed": ("已切换窗口，取消撤回", "你已经切换了窗口，为了安全就不帮你撤回了。"),
            }
            toast, speech = messages.get(
                guard_reason,
                ("没有可撤回的输入", "现在没有可以撤回的语音输入。"),
            )
            print(f"[Tool:undo_last_input] 拒绝撤回 ({guard_reason}, current_app={current_app!r})", flush=True)
            self._emit_activity(toast)
            self._emit_toast(toast)
            return {"ok": False, "reason": guard_reason, "message": speech}

        ok, reason = press_undo_key()
        if ok:
            self.last_injection.consume_undo()
            # Brief settle so a chained type_text in the same ReAct turn doesn't race with Cmd+Z
            time.sleep(0.12)
            print("[Tool:undo_last_input] 已撤回上次输入", flush=True)
            self._emit_activity("已撤回上次输入")
            self._emit_toast("已撤回上次输入")
            return {"ok": True, "undone_text": rec.final_text if rec else ""}
        self._emit_activity("需要开启辅助功能权限" if reason == "accessibility_required" else f"撤回失败: {reason}")
        self._emit_toast("需要开启辅助功能权限" if reason == "accessibility_required" else "撤回失败")
        return {"ok": False, "reason": reason}

    def _tool_get_frontmost_app(self) -> dict[str, object]:
        app_name = get_frontmost_app_name()
        print(f"[Tool:get_frontmost_app] {app_name!r}", flush=True)
        return {"ok": True, "app": app_name or "unknown"}

    def _tool_get_active_page_context(self) -> dict[str, object]:
        panel_ctx = getattr(_turn_audio_ctx, "panel_context", None)
        if panel_ctx is not None:
            if not panel_ctx.include_page:
                return {"ok": False, "reason": "page_context_removed", "app_name": panel_ctx.app_name}
            if panel_ctx.url:
                return {
                    "ok": True,
                    "app_name": panel_ctx.app_name,
                    "window_title": panel_ctx.window_title,
                    "url": panel_ctx.url,
                    "page_title": panel_ctx.page_title,
                    "context_error": "",
                }
            if panel_ctx.context_error:
                return {
                    "ok": False,
                    "reason": panel_ctx.context_error,
                    "app_name": panel_ctx.app_name,
                    "window_title": panel_ctx.window_title,
                }
        ctx = get_frontmost_context()
        if ctx.get("url"):
            return {
                "ok": True,
                "app_name": ctx.get("app_name", ""),
                "window_title": ctx.get("window_title", ""),
                "url": ctx.get("url", ""),
                "page_title": ctx.get("page_title", ""),
                "context_error": "",
            }
        return {
            "ok": False,
            "reason": ctx.get("context_error") or "no_active_page",
            "app_name": ctx.get("app_name", ""),
            "window_title": ctx.get("window_title", ""),
        }

    def _tool_get_current_time(self) -> dict[str, object]:
        info = get_current_time_info()
        print(f"[Tool:get_current_time] {info['date']} {info['time']} {info['weekday']}", flush=True)
        return info

    def _tool_search_recent_notes(self, query: str, days: int) -> dict[str, object]:
        res = search_recent_notes(
            query=query,
            configured_path=self.settings.obsidian_inbox_path,
            days=days,
        )
        print(
            f"[Tool:search_recent_notes] query={query!r} days={days} count={res.get('count', 0)}",
            flush=True,
        )
        return res

    def _tool_open_url(self, url: str) -> dict[str, object]:
        res = execute_open_url(url)
        if res.get("ok"):
            print(f"[Tool:open_url] 已打开 {res.get('url')}", flush=True)
            self._emit_activity(f"已打开网页：{res.get('url')}")
            self._emit_toast("已打开网页")
            if not _is_silent_turn():
                play_done()
        else:
            print(f"[Tool:open_url] 打开失败: {res.get('error')}", flush=True)
            if not _is_silent_turn():
                play_sleep()
        return res

    def _tool_set_system_volume(self, action: str, level: int | None) -> dict[str, object]:
        res = control_system_volume(action, level)
        if res.get("ok"):
            state_lbl = "已静音" if res.get("muted") else f"音量 {res.get('volume')}%"
            print(f"[Tool:set_system_volume] {state_lbl}", flush=True)
            self._emit_activity(state_lbl)
            self._emit_toast(state_lbl)
        else:
            print(f"[Tool:set_system_volume] 失败: {res.get('error')}", flush=True)
            if not _is_silent_turn():
                play_sleep()
        return res

    def _tool_manage_reminder(
        self,
        action: str,
        title: str = "",
        delay_minutes: float | None = None,
        at_time: str = "",
        cancel_all: bool = False,
    ) -> dict[str, object]:
        act = (action or "list").strip().lower()
        if act == "add":
            rem, reason = self.reminders.add(
                title=title,
                delay_minutes=delay_minutes,
                at_time=at_time,
            )
            if rem is None:
                print(f"[Tool:manage_reminder] 添加失败: {reason}", flush=True)
                return {"ok": False, "error": reason}
            due_str = format_reminder_time(rem.due_ts)
            speech = format_reminder_added_speech(rem, delay_minutes=delay_minutes)
            print(f"[Reminder] 已添加: {due_str} · {rem.title} (id={rem.id})", flush=True)
            self._emit_activity(f"提醒：{due_str} · {rem.title}")
            self._emit_toast(f"已设提醒：{due_str} · {rem.title}")
            self._notify_walkie_state()
            return {
                "ok": True,
                "action": "add",
                "id": rem.id,
                "title": rem.title,
                "due_time": due_str,
                "speech": speech,
            }
        if act == "list":
            items = self.reminders.list_active()
            speech = format_reminders_list_speech(items)
            print(f"[Reminder] 查询: {len(items)} 条", flush=True)
            return {
                "ok": True,
                "action": "list",
                "count": len(items),
                "reminders": [
                    {
                        "id": r.id,
                        "title": r.title,
                        "due_time": format_reminder_time(r.due_ts),
                    }
                    for r in items
                ],
                "speech": speech,
            }
        if act == "cancel":
            removed = self.reminders.cancel(query=title, cancel_all=cancel_all)
            if removed:
                titles = [r.title for r in removed]
                print(f"[Reminder] 已取消 {len(removed)} 条: {titles}", flush=True)
                self._emit_activity(f"已取消提醒：{'、'.join(titles)}")
                self._emit_toast(f"已取消 {len(removed)} 条提醒")
                self._notify_walkie_state()
                return {
                    "ok": True,
                    "action": "cancel",
                    "canceled_count": len(removed),
                    "canceled_titles": titles,
                }
            print(f"[Reminder] 未找到可取消的提醒 (query={title!r})", flush=True)
            return {"ok": False, "action": "cancel", "error": "reminder_not_found"}
        return {"ok": False, "error": f"unsupported_reminder_action:{act}"}

    def cancel_reminder_by_id(self, reminder_id: str) -> None:
        removed = self.reminders.cancel(reminder_id=reminder_id)
        if removed:
            title = removed[0].title
            print(f"[Reminder] 菜单栏已取消: {title} (id={reminder_id})", flush=True)
            self._emit_activity(f"已取消提醒：{title}")
            self._emit_toast(f"已取消提醒：{title}")
            self._notify_walkie_state()
            play_done()

    def _announce_reminder(self, rem: Reminder) -> None:
        with self.state_lock:
            if self.state != STATE_IDLE or self.muted or self.stop_event.is_set():
                with self._reminder_lock:
                    self._pending_due_reminders.appendleft(rem)
                return
            turn_id = self._advance_turn_locked()
            cancel = self._turn_cancel
            self.state = STATE_SPEAKING
            self._speaking_started_at = time.monotonic()
            self._barge_speech_streak = 0
            self._barge_preroll.clear()
        with self._reminder_lock:
            self._active_due_reminder = rem
            self._active_due_expires_at = time.monotonic() + 90.0
        speech = format_reminder_due_speech(rem.title)
        print(f"[Reminder] 播报提醒: {speech}", flush=True)
        self._emit_state(STATE_SPEAKING, f"提醒：{rem.title}")
        if self.brain is not None:
            self.brain.append_user_message(f"（定时提醒到点：{rem.title}）")
            self.brain.append_assistant_text(speech)
        try:
            if self.tts is not None:
                if self._use_bidi_ws() or self._is_neutts():
                    self.tts.speak_chunks_ws(
                        [speech],
                        cancel,
                        audio_io=self._output_audio_io(turn_id),
                    )
                else:
                    self.tts.speak_stream(
                        [speech],
                        cancel,
                        audio_io=self._output_audio_io(turn_id),
                    )
            else:
                play_wake()
        except Exception as exc:
            print(f"[Reminder] 播报异常: {exc}", flush=True)
            if not cancel.is_set():
                play_wake()
        finally:
            if not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._set_state_for_turn(turn_id, STATE_IDLE)

    def _reminder_loop(self) -> None:
        while not self.stop_event.wait(1.0):
            try:
                due_items = self.reminders.pop_due()
                for rem in due_items:
                    print(f"[Reminder] 到点触发: {rem.title} (id={rem.id})", flush=True)
                    self._emit_activity(f"提醒：{rem.title}")
                    self._emit_toast(f"提醒：{rem.title}")
                    if not self.muted:
                        with self._reminder_lock:
                            self._pending_due_reminders.append(rem)
                            self._active_due_reminder = rem
                            self._active_due_expires_at = time.monotonic() + 90.0
                        self._notify_walkie_state()
                if not self.muted and self._get_state() == STATE_IDLE:
                    next_rem: Reminder | None = None
                    with self._reminder_lock:
                        if self._pending_due_reminders:
                            next_rem = self._pending_due_reminders.popleft()
                    if next_rem is not None:
                        self._announce_reminder(next_rem)
            except Exception as exc:
                print(f"[Reminder] 调度异常: {exc}", flush=True)

    def _save_quick_note(self, turn_id: int, raw_text: str) -> None:
        if not self._is_turn_active(turn_id):
            return
        try:
            stripped = strip_note_command_tail(raw_text)
            final_text, meta = self.polisher.polish(
                stripped,
                enabled=self.settings.obsidian_quick_note_polish,
                force_scene="notes",
            )
            final_text = strip_note_command_tail(final_text)
            if not self._is_turn_active(turn_id):
                return
            if meta.get("used_llm") or final_text != raw_text.strip():
                print(
                    f"[NotePolish | llm={meta.get('used_llm')} | {meta.get('ms')}ms] "
                    f"{raw_text!r} -> {final_text!r}"
                )
            if meta.get("used_llm") and final_text and final_text != stripped.strip():
                try:
                    base_src = str(meta.get("local_text") or stripped)
                    self.vocab_learner.record_polish_diff(base_src, final_text, vocab=self.vocab)
                except Exception:
                    pass
            path, bullet, is_custom = perf.action(
                append_quick_note,
                final_text,
                configured_path=self.settings.obsidian_inbox_path,
                note_format=self.settings.obsidian_note_format,
            )
            if not self._is_turn_active(turn_id):
                return
            self.last_note.record(
                path=path,
                entry=bullet,
                note_format=self.settings.obsidian_note_format,
                preview=final_text,
            )
            toast_label = "已速记到 Obsidian" if is_custom else "已速记到 HeyNote-Inbox.md"
            snippet = final_text if len(final_text) <= 22 else final_text[:22] + "…"
            print(f"[Note] 已速记到 {path}: {bullet}")
            self._emit_activity(f"已速记：{snippet}")
            self._emit_toast(toast_label)
            self._notify_walkie_result("ok", "NOTE SAVED", 2500)
            if self.brain is not None:
                self.brain.append_user_message(f"请帮我记一条笔记：{final_text}")
                self.brain.append_assistant_text("已经整理好，记进今天的笔记了。")
            interrupted = self._play_cue(turn_id, "note_saved")
            if not interrupted and not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._enter_followup_after_guard(turn_id, guard_sec=0.25)
        except Exception as exc:
            perf.mark("error")
            print(f"[Error] 速记写入失败: {exc}")
            self._emit_activity(f"速记失败: {exc}")
            self._emit_toast("速记写入失败")
            self._notify_walkie_result("error", "NOT SAVED", 2000)
            self._play_cue(turn_id, "note_failed")
            if self._is_turn_active(turn_id):
                self._set_state_for_turn(turn_id, STATE_IDLE)

    @perf.worker(1)
    def _handle_quick_note_capture(self, audio: np.ndarray, turn_id: int) -> None:
        cancel = self._cancel_for_turn(turn_id)
        if cancel.is_set():
            return
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            cleaned = strip_wake_prefix(text)
            if not self._is_turn_active(turn_id):
                return
            if not cleaned:
                perf.empty_input()
                print(f"[Note | {stt_ms}ms] (空内容，回到待机)")
                self._emit_activity("未识别到速记内容")
                self._notify_walkie_result("error", "NOT SAVED", 2000)
                self.wake.reset()
                self.idle_vad.reset()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return
            print(f"[Note | {stt_ms}ms] {cleaned}")
            route_text = self.vocab.apply_exact_only(cleaned) if hasattr(self, "vocab") else cleaned
            intent = match_intent(route_text if isinstance(route_text, str) else cleaned, self.settings.app_aliases)
            if intent.kind == "sleep":
                print("[Note] 已取消速记")
                self._emit_activity("已取消语音速记")
                play_sleep()
                self.wake.reset()
                self.idle_vad.reset()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return
            body = intent.target if intent.kind == "quick_note" and intent.target else cleaned
            self._save_quick_note(turn_id, body)
        except Exception as exc:
            perf.mark("error")
            print(f"[Error] 语音速记出错: {exc}")
            self._notify_turn_error(turn_id, exc)

    @perf.worker(1)
    def _handle_dictation(self, audio: np.ndarray, turn_id: int) -> None:
        if not self._is_turn_active(turn_id):
            return
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            cleaned = strip_wake_prefix(text)
            if not self._is_turn_active(turn_id):
                return
            if not cleaned:
                perf.empty_input()
                print(f"[Dictate | {stt_ms}ms] (空内容，回到待机)")
                self._emit_activity("未识别到语音输入")
                self._notify_walkie_result("error", "NOT TYPED", 1800)
                self.wake.reset()
                self.idle_vad.reset()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            print(f"[Dictate | {stt_ms}ms] {cleaned}")
            route_text = self.vocab.apply_exact_only(cleaned) if hasattr(self, "vocab") else cleaned
            intent = match_intent(route_text if isinstance(route_text, str) else cleaned, self.settings.app_aliases)
            if intent.kind == "sleep":
                print("[Dictate] 已取消输入")
                self._emit_activity("已取消语音输入")
                play_sleep()
                self.wake.reset()
                self.idle_vad.reset()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            body, auto_send = split_trailing_send(cleaned)
            self._perform_injection(turn_id, body, auto_send, from_dictate=True)
        except Exception as exc:
            perf.mark("error")
            print(f"[Error] 语音输入出错: {exc}")
            self._notify_turn_error(turn_id, exc)

    def _build_registry(self):
        return build_core_registry(
            save_note_fn=self._tool_save_note,
            read_notes_fn=self._tool_read_today_notes,
            open_app_fn=self._tool_open_app,
            read_selection_fn=self._tool_read_selection,
            type_text_fn=self._tool_type_text,
            press_send_fn=self._tool_press_send,
            undo_last_input_fn=self._tool_undo_last_input,
            get_frontmost_app_fn=self._tool_get_frontmost_app,
            get_active_page_context_fn=self._tool_get_active_page_context,
            get_time_fn=self._tool_get_current_time,
            search_notes_fn=self._tool_search_recent_notes,
            open_url_fn=self._tool_open_url,
            set_volume_fn=self._tool_set_system_volume,
            light_fn=self.light.execute if self.light else None,
            manage_reminder_fn=self._tool_manage_reminder,
            save_note_rich_fn=self._tool_save_note_rich,
            modify_last_note_fn=self._tool_modify_last_note,
            archive_webpage_fn=self._tool_archive_webpage,
            learn_vocab_fn=self._tool_learn_vocabulary_alias,
            manage_vocab_fn=self._tool_manage_vocabulary,
            allowed_apps=tuple(self.command_table.apps.keys()),
        )

    def _sync_vocab_hot_reload(self) -> None:
        vocab_terms = " ".join(e.term for e in self.vocab.entries if e.term)
        stt_obj = getattr(self, "stt", None)
        if stt_obj is not None and hasattr(stt_obj, "update_context_words"):
            try:
                stt_obj.update_context_words(vocab_terms)
            except Exception:
                pass
        domain_vocab = self.vocab.domain_vocabulary_str()
        vocab_hints = self.vocab.sounds_like_hints_str()
        for brain in (getattr(self, "brain", None), getattr(self, "panel_brain", None)):
            if brain is not None and hasattr(self, "registry"):
                try:
                    brain.update_tools(
                        tools_schema=self.registry.openai_schemas(),
                        capabilities_text=self.registry.describe_capabilities(),
                        domain_vocab=domain_vocab,
                        personal_memory=self.personal_memory,
                        vocab_hints=vocab_hints,
                    )
                except Exception:
                    pass

    def _handle_vocab_slash_command(self, raw: str) -> tuple[bool, str]:
        m = re.match(r"^/vocab(?:\s+(.*))?$", (raw or "").strip(), re.IGNORECASE)
        if not m:
            return False, ""
        body = (m.group(1) or "").strip()
        if not body or body.lower() == "list":
            entries = self.vocab.list_all_entries()
            rules = self.vocab.list_custom_rules()
            lines = [f"当前词表共 {len(entries)} 个专词、{len(rules)} 条纠错规则："]
            for r in rules[:40]:
                lines.append(f"- `{r['wrong']}` → `{r['right']}` ({r['mode']})")
            return True, "\n".join(lines)
        m_del = re.match(r"^(?:del|rm|remove)\s+(.+)$", body, re.IGNORECASE)
        if m_del:
            res = self.vocab.remove_alias(m_del.group(1).strip())
            if res.get("ok"):
                return True, f"已移除规则：`{res['wrong']}`。"
            return True, f"未移除：{res.get('message', res.get('error', ''))}"
        if "=" in body:
            wrong, right_part = body.split("=", 1)
            mode = "auto"
            if ":" in right_part:
                right, mode_raw = right_part.rsplit(":", 1)
                if mode_raw.strip().lower() in ("auto", "exact", "substring", "hint"):
                    mode = mode_raw.strip().lower()
                else:
                    right = right_part
            else:
                right = right_part
            res = self.vocab.add_alias(wrong.strip(), right.strip(), mode=mode)
            if res.get("ok"):
                return True, f"已记住：`{res['wrong']}` → `{res['right']}`（模式：`{res['mode']}`，立即生效）。"
            return True, f"添加失败：{res.get('message', res.get('error', ''))}"
        return True, "用法：`/vocab 错词=正词`（可选 `:exact` / `:substring` / `:hint`）、`/vocab del 错词` 或 `/vocab list`。"

    def _tool_learn_vocabulary_alias(self, wrong: str, right: str, mode: str = "auto") -> dict:
        res = self.vocab.add_alias(wrong, right, mode=mode)
        if res.get("ok"):
            print(
                f"[Vocab] 已记住规则: {res['wrong']} -> {res['right']} (mode={res['mode']})",
                flush=True,
            )
            self._emit_activity(f"已记住：{res['wrong']} → {res['right']}")
        return res

    def _tool_manage_vocabulary(self, action: str, wrong: str = "", right: str = "", index: int = 0) -> dict:
        act = (action or "").strip().lower()
        if act == "list":
            entries = self.vocab.list_all_entries()
            rules = self.vocab.list_custom_rules()
            return {"ok": True, "entry_count": len(entries), "rule_count": len(rules), "rules": rules, "terms": [e["term"] for e in entries]}
        if act == "remove":
            res = self.vocab.remove_alias(wrong, right)
            if res.get("ok"):
                print(f"[Vocab] 已移除规则: {wrong} (removed={res.get('removed')})", flush=True)
            return res
        if act == "review_candidates":
            pending = self.vocab_learner.list_pending(min_count=2)
            return {"ok": True, "count": len(pending), "candidates": pending[:15]}
        if act in ("accept_candidate", "reject_candidate"):
            w, r = wrong, right
            if (not w or not r) and index >= 1:
                pending = self.vocab_learner.list_pending(min_count=2)
                if 1 <= index <= len(pending):
                    w = str(pending[index - 1].get("wrong", ""))
                    r = str(pending[index - 1].get("right", ""))
            if not w or not r:
                return {"ok": False, "error": "missing_candidate", "message": "请提供候选序号或 wrong/right 词对。"}
            if act == "accept_candidate":
                res = self.vocab_learner.accept(w, r, self.vocab)
                if res.get("ok"):
                    print(f"[VocabLearn] 已采纳候选: {w} -> {r}", flush=True)
                return res
            res = self.vocab_learner.reject(w, r)
            print(f"[VocabLearn] 已忽略候选: {w} -> {r}", flush=True)
            return res
        return {"ok": False, "error": f"unknown_action:{act}"}

    def _close_mcp_clients(self) -> None:
        for client in self._ext_report.mcp_clients:
            try:
                client.close()
            except Exception:
                pass
        self._ext_report.mcp_clients.clear()

    def reload_extensions(self) -> tuple[int, int, int]:
        """Hot-reload commands.yaml, custom_tools.json, MCP servers, and memory.md without restarting HeyNote.app."""
        self._discard_pause_capture()
        self._close_mcp_clients()
        self.command_table = load_command_table(
            configured_path=self.settings.commands_path,
            project_root=self.settings.project_root,
            base_apps=self.settings.app_aliases,
        )
        new_registry = self._build_registry()
        report = load_extensions_into_registry(
            new_registry,
            config_path=self.settings.custom_tools_path,
            project_root=self.settings.project_root,
            explicit_proxy=self.settings.web_proxy_url,
        )
        self.registry = new_registry
        self._ext_report = report
        self.personal_memory, self.memory_path, self.memory_truncated = load_personal_memory(
            configured_path=self.settings.memory_path,
            project_root=self.settings.project_root,
        )
        if self.agent is not None:
            self.agent.set_registry(new_registry)
        if self.panel_agent is not None:
            self.panel_agent.set_registry(new_registry)
        if self.brain is not None:
            self.brain.update_tools(
                tools_schema=new_registry.openai_schemas(),
                capabilities_text=new_registry.describe_capabilities(),
                domain_vocab=self.vocab.domain_vocabulary_str(),
                personal_memory=self.personal_memory,
                vocab_hints=self.vocab.sounds_like_hints_str(),
            )
        if self.panel_brain is not None:
            self.panel_brain.update_tools(
                tools_schema=new_registry.openai_schemas(),
                capabilities_text=new_registry.describe_capabilities(),
                domain_vocab=self.vocab.domain_vocabulary_str(),
                personal_memory=self.personal_memory,
                vocab_hints=self.vocab.sounds_like_hints_str(),
            )
        custom_n = len(report.loaded_custom)
        mcp_n = len(report.loaded_mcp)
        err_n = len(report.errors) + len(self.command_table.errors)
        msg = (
            f"已重载：工具 {len(new_registry.names())} · "
            f"指令表 {len(self.command_table.apps)}应用/{self.command_table.custom_count}自定义 · "
            f"记忆 {len(self.personal_memory)} 字"
        )
        if err_n:
            msg += f"（{err_n} 项跳过）"
        print(
            f"[Extensions] {msg} custom={custom_n} mcp={mcp_n} "
            f"ext_errors={report.errors} cmd_errors={self.command_table.errors}",
            flush=True,
        )
        self._emit_activity(msg)
        self._emit_toast(msg)
        play_done()
        return custom_n, mcp_n, err_n

    def _notify_turn_error(self, turn_id: int, exc: BaseException) -> None:
        if not self._is_turn_active(turn_id) or self.stop_event.is_set():
            return
        spoken_msg, short_ui = format_turn_error_message(exc)
        self._emit_activity(f"失败：{short_ui}")
        self._emit_toast(spoken_msg)
        self._notify_walkie_result("error", "ERROR", 2000)
        play_sleep()
        if not _is_silent_turn():
            cancel = self._cancel_for_turn(turn_id)
            if self._set_state_for_turn(turn_id, STATE_SPEAKING):
                self._emit_state(STATE_SPEAKING, spoken_msg)
                speak_offline_say(spoken_msg, cancel)
        if self._is_turn_active(turn_id):
            self._set_state_for_turn(turn_id, STATE_IDLE)

    @perf.worker(1)
    def _handle_utterance(self, audio: np.ndarray, turn_id: int) -> None:
        if not self._is_turn_active(turn_id):
            return
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            cleaned = strip_wake_prefix(text)
            if not self._is_turn_active(turn_id):
                return
            if not cleaned:
                perf.empty_input()
                print(f"[STT {stt_ms}ms] (空内容，回到待机)")
                self.wake.reset()
                self.idle_vad.reset()
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return
            self._handle_text_utterance(cleaned, turn_id, stt_ms=stt_ms)
        except Exception as exc:
            perf.mark("error")
            print(f"[Error] 处理请求时出错: {exc}")
            self._notify_turn_error(turn_id, exc)

    def _speak_local_reply(
        self,
        turn_id: int,
        user_text: str,
        reply_text: str,
    ) -> None:
        """Speak a deterministic local fast-path reply using pre-warmed Doubao WS (zero LLM)."""
        cancel = self._cancel_for_turn(turn_id)
        if cancel.is_set():
            return
        if self.brain is not None:
            self.brain.append_user_message(user_text)
            self.brain.append_assistant_text(reply_text)
        print(f"[Hey Note] {reply_text}", flush=True)
        self._emit_activity(f"答：{reply_text[:22]}{'…' if len(reply_text) > 22 else ''}")

        if self.tts is None:
            if not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._enter_followup_after_guard(turn_id, guard_sec=0.25)
            return

        self.wake.reset()
        self.barge_vad.reset()
        if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
            return
        self._emit_state(STATE_SPEAKING, reply_text)

        use_ws = self._use_bidi_ws()
        use_neutts = self._is_neutts()
        t0 = time.perf_counter()
        logged = False

        def _on_first_audio() -> None:
            nonlocal logged
            if not logged:
                logged = True
                ms = int((time.perf_counter() - t0) * 1000)
                if use_neutts:
                    mode = "Local+NeuTTS"
                else:
                    mode = "Local+WS" if use_ws else "Local+HTTP"
                print(f"[Timing|{mode}] LLM首块=0ms | 首声={ms}ms", flush=True)

        interrupted = False
        out_io = self._output_audio_io(turn_id)
        if use_ws:
            bidi_session = self._take_bidi_ws()
            try:
                _spoken, interrupted = self.tts.speak_chunks_ws(
                    [reply_text],
                    cancel,
                    audio_io=out_io,
                    bidi_session=bidi_session,
                    on_first_audio=_on_first_audio,
                )
            except Exception:
                if bidi_session is not None:
                    bidi_session.close()
                raise
        else:
            _spoken, interrupted = self.tts.speak_stream(
                [reply_text],
                cancel,
                audio_io=out_io,
                on_first_audio=_on_first_audio,
            )

        if not interrupted and not self.stop_event.is_set() and self._is_turn_active(turn_id):
            self._enter_followup_after_guard(turn_id, guard_sec=0.25)
        elif not self.stop_event.is_set() and self._is_turn_active(turn_id):
            self._set_state_for_turn(turn_id, STATE_IDLE)

    def _handle_light(self, turn_id: int, text: str, target: str) -> None:
        if not self._is_turn_active(turn_id):
            return
        action, _, value = target.partition(":")
        args: dict[str, object] = {"action": action}
        if action == "effect":
            args["effect"] = value
        elif value:
            args["level"] = int(value)
        result = run_turn_tool(self._cancel_for_turn(turn_id), self.registry.execute, "control_light", args)
        if not self._is_turn_active(turn_id):
            return
        message = light_status(result)
        if not result["ok"] or action == "get":
            self._speak_local_reply(turn_id, text, message)
            return
        self._emit_activity(message)
        self._emit_toast(message)
        self._notify_walkie_result("ok", "LIGHT ON" if result["on"] else "LIGHT OFF", 1800)
        interrupted = self._play_cue(turn_id, "light_done")
        if not interrupted:
            self._enter_followup_after_guard(turn_id, chime=False)
        elif self._is_turn_active(turn_id):
            self._set_state_for_turn(turn_id, STATE_IDLE)

    @perf.worker(1)
    def _handle_text_utterance(self, cleaned: str, turn_id: int, stt_ms: int = 0) -> None:
        cancel = self._cancel_for_turn(turn_id)
        if cancel.is_set():
            return
        try:
            print(f"[User | {stt_ms}ms] {cleaned}")
            is_vocab_meta = _is_vocab_meta_utterance(cleaned)
            vocab_obj = getattr(self, "vocab", None)
            if vocab_obj is not None:
                try:
                    vocab_obj.reload_if_changed()
                    if not is_vocab_meta:
                        normalized = vocab_obj.apply_local_replacements(cleaned)
                        if isinstance(normalized, str) and normalized != cleaned:
                            print(f"[Vocab] {cleaned!r} -> {normalized!r}", flush=True)
                            cleaned = normalized
                except Exception:
                    pass
            self._emit_activity(f"问：{cleaned[:22]}{'…' if len(cleaned) > 22 else ''}")
            self._emit_state(STATE_THINKING, f"问：{cleaned}")

            perf.mark("route_start")
            pending_confirm = self.agent is not None and self.agent.has_pending_confirmation()
            if not pending_confirm and not is_vocab_meta:
                intent = match_intent(cleaned, command_table=self.command_table,
                                      light_enabled=self.light is not None)
                if cancel.is_set():
                    return
                if intent.kind != "none":
                    perf.mark("route_local")
                if intent.kind == "light":
                    self._handle_light(turn_id, cleaned, intent.target)
                    return
                if intent.kind == "open_app":
                    ok = perf.action(execute_open_app, intent.target)
                    if ok:
                        print(f"[Local] 已打开 {intent.target}")
                        if self.brain is not None:
                            self.brain.append_user_message(cleaned)
                            self.brain.append_assistant_text(f"已为你打开 {intent.target}。")
                        self._emit_activity(f"已打开 {intent.target}")
                        self._emit_toast(f"已打开 {intent.target}")
                        interrupted = self._play_cue(turn_id, "app_opened")
                        if not interrupted and self._is_turn_active(turn_id):
                            self._enter_followup_after_guard(turn_id, guard_sec=0.25)
                    else:
                        print(f"[Local] 打开 {intent.target} 失败")
                        self._emit_activity(f"打开 {intent.target} 失败")
                        play_sleep()
                        self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "open_url":
                    label = intent.reply_text or intent.target
                    res = perf.action(execute_open_url, intent.target)
                    if res.get("ok"):
                        print(f"[Local] 已打开网址 {label} ({intent.target})")
                        if self.brain is not None:
                            self.brain.append_user_message(cleaned)
                            self.brain.append_assistant_text(f"已为你打开 {label}。")
                        self._emit_activity(f"已打开 {label}")
                        self._emit_toast(f"已打开 {label}")
                        interrupted = self._play_cue(turn_id, "app_opened")
                        if not interrupted and self._is_turn_active(turn_id):
                            self._enter_followup_after_guard(turn_id, guard_sec=0.25)
                    else:
                        print(f"[Local] 打开网址 {label} 失败: {res.get('error')}")
                        self._emit_activity(f"打开 {label} 失败")
                        self._emit_toast(f"打开 {label} 失败")
                        play_sleep()
                        self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "open_folder":
                    label = intent.reply_text or intent.target
                    res = perf.action(execute_open_folder, intent.target)
                    if res.get("ok"):
                        print(f"[Local] 已打开目录 {label} ({res.get('path')})")
                        if self.brain is not None:
                            self.brain.append_user_message(cleaned)
                            self.brain.append_assistant_text(f"已为你打开 {label}。")
                        self._emit_activity(f"已打开 {label}")
                        self._emit_toast(f"已打开 {label}")
                        interrupted = self._play_cue(turn_id, "app_opened")
                        if not interrupted and self._is_turn_active(turn_id):
                            self._enter_followup_after_guard(turn_id, guard_sec=0.25)
                    else:
                        err = str(res.get("error", ""))
                        msg = f"目录不存在：{label}" if err == "folder_not_found" else f"打开 {label} 失败"
                        print(f"[Local] {msg} ({res.get('path')})")
                        self._emit_activity(msg)
                        self._emit_toast(msg)
                        play_sleep()
                        self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "system_action":
                    act = intent.target
                    res = perf.action(execute_system_action, act)
                    if act.startswith("volume_"):
                        reply = format_volume_speech(res) if res.get("ok") else "调节音量失败了。"
                        self._speak_local_reply(turn_id, cleaned, reply)
                        return
                    labels = {
                        "lock_screen": "已锁定屏幕",
                        "sleep_display": "已关闭屏幕",
                        "open_settings": "已打开系统设置",
                    }
                    label = labels.get(act, f"已执行 {act}")
                    if res.get("ok"):
                        print(f"[Local] {label}")
                        self._emit_activity(label)
                        self._emit_toast(label)
                        if act == "open_settings":
                            if self.brain is not None:
                                self.brain.append_user_message(cleaned)
                                self.brain.append_assistant_text("已为你打开系统设置。")
                            interrupted = self._play_cue(turn_id, "app_opened")
                            if not interrupted and self._is_turn_active(turn_id):
                                self._enter_followup_after_guard(turn_id, guard_sec=0.25)
                        else:
                            play_done()
                            self._set_state_for_turn(turn_id, STATE_IDLE)
                    else:
                        print(f"[Local] 系统动作 {act} 失败: {res.get('error')}")
                        self._emit_activity(f"执行失败: {act}")
                        self._emit_toast("系统动作执行失败")
                        play_sleep()
                        self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "sleep":
                    print("[Local] 已休眠待机")
                    self._emit_activity("已回到待机")
                    play_sleep()
                    self.wake.reset()
                    self.idle_vad.reset()
                    self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "clear_memory":
                    if self.brain is not None:
                        perf.action(self.brain.clear_memory)
                    print("[Local] 已清空对话记忆")
                    self._emit_activity("已清空对话记忆")
                    self._emit_toast("已清空对话记忆")
                    play_done()
                    self._set_state_for_turn(turn_id, STATE_IDLE)
                    return

                if intent.kind == "get_time":
                    info = perf.action(self._tool_get_current_time)
                    reply = format_time_speech(info, include_date=(intent.target == "date"))
                    self._speak_local_reply(turn_id, cleaned, reply)
                    return

                if intent.kind == "set_volume":
                    if intent.target.startswith("set:"):
                        act, lvl = "set", int(intent.target.split(":", 1)[1])
                    else:
                        act, lvl = intent.target, None
                    res = perf.action(self._tool_set_system_volume, act, lvl)
                    reply = format_volume_speech(res) if res.get("ok") else "调节音量失败了。"
                    self._speak_local_reply(turn_id, cleaned, reply)
                    return

                if intent.kind == "add_reminder":
                    try:
                        payload = json.loads(intent.target)
                    except json.JSONDecodeError:
                        payload = {}
                    title = str(payload.get("title", "")).strip() or "倒计时结束"
                    delay_val = payload.get("delay_minutes")
                    delay_min = float(delay_val) if delay_val is not None else None
                    at_time = str(payload.get("at_time", "")).strip()
                    if at_time and payload.get("tomorrow"):
                        tmr = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
                        at_time = f"{tmr} {at_time}"
                    res = perf.action(self._tool_manage_reminder, "add", title, delay_min, at_time, False)
                    reply = str(res.get("speech", "")) if res.get("ok") else "没能设好这个提醒。"
                    self._speak_local_reply(turn_id, cleaned, reply)
                    return

                if intent.kind == "list_reminders":
                    res = perf.action(self._tool_manage_reminder, "list")
                    reply = str(res.get("speech", "你现在没有待触发的提醒。"))
                    self._speak_local_reply(turn_id, cleaned, reply)
                    return

                if intent.kind == "quick_note_mode":
                    self._play_cue(turn_id, "note_ready", next_mode="note")
                    return

                if intent.kind == "quick_note":
                    self._save_quick_note(turn_id, intent.target)
                    return

                if intent.kind == "dictate_mode":
                    self._play_cue(turn_id, "dictate_ready", next_mode="dictate")
                    return

                if intent.kind == "send_now":
                    self._perform_injection(turn_id, "", auto_send=True)
                    return

                if intent.kind == "undo_input":
                    explicit_typing = any(w in cleaned for w in ("输入", "打字", "输出", "打的字"))
                    inj_ts = self.last_injection.latest_timestamp()
                    note_ts = self.last_note.latest_timestamp()
                    should_delegate_to_planner = (
                        intent.target != "redictate"
                        and not explicit_typing
                        and (inj_ts is None or (note_ts is not None and note_ts > inj_ts))
                        and note_ts is not None
                    )
                    if not should_delegate_to_planner:
                        self._perform_undo(turn_id, redictate=(intent.target == "redictate"))
                        return

                if intent.kind == "type_text":
                    self._perform_injection(turn_id, intent.target, auto_send=intent.auto_send)
                    return

            perf.mark("route_agent")
            # Offline fallback (no DeepSeek API key configured)
            if self.agent is None or self.brain is None:
                perf.mark("error")
                self._speak_notice(
                    turn_id,
                    "你还没把 DeepSeek 密钥填进配置里，现在只能帮你执行打开软件、速记和语音输入这类本地指令哦。",
                )
                self._set_state_for_turn(turn_id, STATE_IDLE)
                return

            if cancel.is_set():
                return
            self.wake.reset()
            self.barge_vad.reset()

            use_ws = self._use_bidi_ws()
            use_neutts = self._is_neutts()
            turn_t0 = time.perf_counter()

            # Leave time for the model's first text before this unused session expires.
            bidi_session = self._take_bidi_ws(max_age=9.0) if use_ws else None
            llm_first_ms = 0
            first_audio_ms: list[int] = []
            subtitle_buf = ""
            full_reply_buf = ""

            def _on_first_llm(ms: int) -> None:
                nonlocal llm_first_ms
                llm_first_ms = ms

            def _on_first_audio() -> None:
                if not first_audio_ms:
                    ms = int((time.perf_counter() - turn_t0) * 1000)
                    first_audio_ms.append(ms)
                    if use_neutts:
                        mode = "NeuTTS"
                    else:
                        mode = "WS" if use_ws else "HTTP"
                    print(f"[Timing|{mode}] LLM首块={llm_first_ms}ms | 首声={ms}ms", flush=True)

            def _on_text_chunk(piece: str) -> None:
                nonlocal subtitle_buf, full_reply_buf
                if cancel.is_set():
                    return
                subtitle_buf += piece
                full_reply_buf += piece
                if len(subtitle_buf) > 42:
                    subtitle_buf = subtitle_buf[-36:]
                self._emit_state(STATE_SPEAKING, subtitle_buf, caption_text=full_reply_buf)

            def _on_sentence_spoken(sentence: str) -> None:
                nonlocal full_reply_buf
                if not cancel.is_set():
                    print(f"[Hey Note] {sentence}", flush=True)
                    full_reply_buf = (
                        f"{full_reply_buf}\n{sentence}" if full_reply_buf else sentence
                    )
                    self._emit_state(STATE_SPEAKING, sentence, caption_text=full_reply_buf)

            def _on_before_speak() -> bool:
                return self._set_state_for_turn(turn_id, STATE_SPEAKING)

            def _speak_stream(stream, _unused) -> tuple[str, bool]:
                nonlocal bidi_session
                if cancel.is_set():
                    return "", True
                if self.tts is not None:
                    if use_ws or use_neutts:
                        ws_sess = bidi_session
                        bidi_session = None
                        return self.tts.speak_chunks_ws(
                            stream,
                            cancel,
                            audio_io=self._output_audio_io(turn_id),
                            bidi_session=ws_sess,
                            on_text_sent=_on_text_chunk,
                            on_first_audio=_on_first_audio,
                        )
                    return self.tts.speak_stream(
                        stream,
                        cancel,
                        audio_io=self._output_audio_io(turn_id),
                        on_sentence_spoken=_on_sentence_spoken,
                        on_first_audio=_on_first_audio,
                    )
                parts: list[str] = []
                interrupted_local = False
                for s in stream:
                    if cancel.is_set():
                        interrupted_local = True
                        break
                    print(f"[Hey Note | 无TTS] {s}", flush=True)
                    parts.append(s)
                return "".join(parts), interrupted_local

            def _on_tool_event(name: str, result: dict[str, object]) -> None:
                nonlocal bidi_session
                if cancel.is_set():
                    return
                if (
                    use_ws
                    and self.tts is not None
                    and bidi_session is not None
                    and not bidi_session.is_usable(max_age=10.0)
                ):
                    bidi_session.close(wait=False)
                    bidi_session = self.tts.open_bidi_session()
                step_labels = {
                    "read_selection": "正在读取选区…",
                    "read_today_notes": "正在查询今天笔记…",
                    "search_recent_notes": "正在检索最近笔记…",
                    "save_note": "正在保存笔记…",
                    "modify_last_note": "正在更新刚才的笔记…",
                    "open_app": "正在打开应用…",
                    "open_url": "正在打开网页…",
                    "type_text": "正在输入文字…",
                    "press_send": "正在触发发送…",
                    "undo_last_input": "正在撤回上次输入…",
                    "get_frontmost_app": "正在感知前台应用…",
                    "get_current_time": "正在读取当前时间…",
                    "set_system_volume": "正在调节音量…",
                    "manage_reminder": "正在处理提醒…",
                }
                if name in step_labels and result.get("ok"):
                    self._emit_state(STATE_THINKING, step_labels[name])
                if name == "save_note" and not result.get("ok"):
                    print(f"[Tool:save_note] 写入失败: {result.get('error')}", flush=True)
                    self._emit_activity(f"速记失败：{result.get('error', '未知错误')}")
                    self._emit_toast("速记写入失败")
                    play_sleep()

            def _play_cue_cb(cue_key: str) -> tuple[bool, bool]:
                if not self._set_state_for_turn(turn_id, STATE_SPEAKING):
                    return False, True
                if cue_key == "note_ready":
                    self._pending_listen_mode = "note"
                elif cue_key == "dictate_ready":
                    self._pending_listen_mode = "dictate"
                else:
                    self._pending_listen_mode = "listen"
                lbl = self.cues.cue_text(cue_key)
                if lbl:
                    self._emit_state(STATE_SPEAKING, lbl)
                played, intr = self.cues.play(
                    cue_key,
                    self._output_audio_io(turn_id),
                    cancel_event=cancel,
                )
                return played, intr

            def _on_working_cue() -> threading.Event | None:
                out_io = self._output_audio_io(turn_id)
                if (
                    out_io is None
                    or not self.cues.has_cue("working")
                    or cancel.is_set()
                    or not self._is_turn_active(turn_id)
                ):
                    return None
                done = threading.Event()
                lbl = self.cues.cue_text("working")

                def _play_bg() -> None:
                    try:
                        if cancel.is_set():
                            return
                        if lbl:
                            self._emit_state(STATE_THINKING, lbl)
                        self.cues.play(
                            "working",
                            out_io,
                            cancel_event=cancel,
                        )
                    finally:
                        done.set()

                threading.Thread(target=perf.bound(_play_bg), daemon=True).start()
                return done

            try:
                if _wants_deep_thinking(cleaned):
                    with self.state_lock:
                        if self._turn_id != turn_id or cancel.is_set():
                            return
                        self._deep_thinking_active = True
                    self._emit_state(STATE_THINKING, "深度思考中…")
                outcome = self.agent.handle_turn(
                    user_text=cleaned,
                    cancel_event=cancel,
                    chunk_mode="ws" if use_ws else "sentence",
                    speak_stream_fn=_speak_stream,
                    on_tool_event=_on_tool_event,
                    on_before_speak=_on_before_speak,
                    on_first_llm_chunk=_on_first_llm,
                    play_cue_fn=_play_cue_cb,
                    on_working_cue=_on_working_cue,
                )
            finally:
                with self.state_lock:
                    if self._turn_id == turn_id:
                        self._deep_thinking_active = False
                if bidi_session is not None:
                    bidi_session.close(wait=False)
                if not cancel.is_set():
                    self._notify_walkie_state()

            if cancel.is_set():
                return

            if outcome.used_deep_thinking:
                print(
                    f"[DeepThink] 本轮已启用按需深度思考 (LLM首块={outcome.llm_first_ms}ms)",
                    flush=True,
                )
            spoken = outcome.spoken_text
            interrupted = outcome.interrupted
            if spoken:
                print(f"[Hey Note] {spoken}", flush=True)
                self._emit_activity(f"答：{spoken[:22]}{'…' if len(spoken) > 22 else ''}")

            if not interrupted and not self.stop_event.is_set() and self._is_turn_active(turn_id):
                if outcome.next_mode in ("note", "dictate"):
                    if self._wait_and_chime_before_listen(turn_id, guard_sec=0.22):
                        self._pending_listen_mode = "listen"
                        self._drain_audio_queue()
                        if outcome.next_mode == "note":
                            self._start_note_capturing(expected_turn=turn_id)
                        else:
                            self._start_dictating(expected_turn=turn_id)
                else:
                    self._enter_followup_after_guard(turn_id, guard_sec=0.25)
            elif not self.stop_event.is_set() and self._is_turn_active(turn_id):
                self._pending_listen_mode = "listen"
                self._set_state_for_turn(turn_id, STATE_IDLE)
        except Exception as exc:
            perf.mark("error")
            print(f"[Error] 处理请求时出错: {exc}")
            self._notify_turn_error(turn_id, exc)

    # --- Unified dual-modal (QuickPanel & programmatic) controls ---

    def _maybe_expire_panel_session(self) -> None:
        if (
            self._panel_last_active_at > 0
            and (time.monotonic() - self._panel_last_active_at) > _PANEL_SESSION_IDLE_SEC
        ):
            self.clear_panel_session()

    def clear_panel_session(self) -> None:
        """Reset QuickPanel conversation history and untrusted-web session guards."""
        self.cancel_panel_turn()
        if self.panel_brain is not None:
            self.panel_brain.clear_memory()
        if self.panel_agent is not None:
            self.panel_agent.reset_session_guards()
        self._panel_last_active_at = 0.0
        self._active_panel_context = None

    def cancel_panel_turn(self) -> None:
        """Explicitly cancel active QuickPanel generation and stop any on-demand speech."""
        with self._panel_lock:
            self._panel_cancel.set()
            self._panel_turn_id += 1
        if self._on_demand_panel_speech:
            self._on_demand_panel_speech = False
            self._cancel_current_turn()
            self._set_state(STATE_IDLE)

    def _run_local_intent_text(
        self,
        cleaned: str,
        context_snapshot: ContextSnapshot | None,
    ) -> tuple[bool, str]:
        """Execute deterministic zero-LLM local intents in text mode with ZERO TTS/cues."""
        handled_slash, slash_reply = self._handle_vocab_slash_command(cleaned)
        if handled_slash:
            return True, slash_reply
        if _is_vocab_meta_utterance(cleaned):
            return False, ""
        vocab_obj = getattr(self, "vocab", None)
        if vocab_obj is not None:
            try:
                vocab_obj.reload_if_changed()
                norm = vocab_obj.apply_local_replacements(cleaned)
                if isinstance(norm, str) and norm != cleaned:
                    cleaned = norm
            except Exception:
                pass
        if context_snapshot is not None and context_snapshot.has_any_context():
            # Let the planner handle page/selection-aware requests properly.
            return False, ""
        intent = match_intent(
            cleaned,
            command_table=self.command_table,
            light_enabled=self.light is not None,
        )
        if intent.kind in ("none", "dictate_mode", "quick_note_mode", "quick_note", "type_text", "send_now", "undo_input"):
            return False, ""
        if intent.kind == "clear_memory":
            self.clear_panel_session()
            return True, "已清空当前文字对话记忆。"
        if intent.kind == "sleep":
            return True, "好的，已待机（按 Esc 隐藏窗口）。"
        if intent.kind == "open_app":
            ok = execute_open_app(intent.target)
            return True, f"已打开 {intent.target}。" if ok else f"打开 {intent.target} 失败。"
        if intent.kind == "open_url":
            res = execute_open_url(intent.target)
            label = intent.reply_text or intent.target
            return True, f"已打开 {label}（{intent.target}）。" if res.get("ok") else f"打开 {label} 失败：{res.get('error', '')}"
        if intent.kind == "open_folder":
            res = execute_open_folder(intent.target)
            label = intent.reply_text or intent.target
            return True, f"已打开目录 {label}。" if res.get("ok") else f"打开目录 {label} 失败：{res.get('error', '')}"
        if intent.kind == "get_time":
            info = self._tool_get_current_time()
            return True, format_time_speech(info, include_date=(intent.target == "date"))
        if intent.kind == "set_volume":
            if intent.target.startswith("set:"):
                act, lvl = "set", int(intent.target.split(":", 1)[1])
            else:
                act, lvl = intent.target, None
            res = self._tool_set_system_volume(act, lvl)
            return True, format_volume_speech(res) if res.get("ok") else f"调节音量失败：{res.get('error', '')}"
        if intent.kind == "light":
            action, _, value = intent.target.partition(":")
            args: dict[str, object] = {"action": action}
            if action == "effect":
                args["effect"] = value
            elif value:
                args["level"] = int(value)
            res = self.registry.execute("control_light", args)
            return True, light_status(res)
        if intent.kind == "list_reminders":
            res = self._tool_manage_reminder("list")
            return True, str(res.get("speech", "你现在没有待触发的提醒。"))
        if intent.kind == "add_reminder":
            try:
                payload = json.loads(intent.target)
            except json.JSONDecodeError:
                payload = {}
            title = str(payload.get("title", "")).strip() or "倒计时结束"
            delay_val = payload.get("delay_minutes")
            delay_min = float(delay_val) if delay_val is not None else None
            at_time = str(payload.get("at_time", "")).strip()
            if at_time and payload.get("tomorrow"):
                tmr = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
                at_time = f"{tmr} {at_time}"
            res = self._tool_manage_reminder("add", title, delay_min, at_time, False)
            return True, str(res.get("speech", "")) if res.get("ok") else f"没能设好提醒：{res.get('error', '')}"
        return False, ""

    def submit_turn(
        self,
        request: TurnRequest,
        callbacks: TurnCallbacks | None = None,
        *,
        sync: bool = False,
    ) -> int:
        """Unified dual-modal entry point supporting all 4 (input_mode, output_mode) combos.

        Zero-TTS invariant: when resolved output_mode == 'text', this method NEVER
        warms up or calls TTS, VoiceCuePlayer, or system sound chimes.
        """
        cb = callbacks or TurnCallbacks()
        cleaned = (request.text or "").strip()
        output_mode = resolve_default_output_mode(
            request.invocation_source, request.output_mode
        )
        if not cleaned:
            if cb.on_complete is not None:
                cb.on_complete("", False)
            return 0

        if output_mode == "voice":
            # Delegate to standard voice path (supports text -> voice & voice -> voice).
            turn_id = self._begin_thinking_turn("panel_voice")
            def _voice_runner() -> None:
                self._warmup_connections()
                self._handle_text_utterance(cleaned, turn_id, stt_ms=0)
                if cb.on_complete is not None:
                    cb.on_complete("", False)
            if sync:
                _voice_runner()
            else:
                threading.Thread(target=_voice_runner, daemon=True).start()
            return turn_id

        # Text output mode: strictly zero TTS, zero cues, zero WS prewarm.
        self._maybe_expire_panel_session()
        with self._panel_lock:
            self._panel_cancel.set()
            self._panel_turn_id += 1
            turn_id = self._panel_turn_id
            cancel = threading.Event()
            self._panel_cancel = cancel
            self._panel_last_active_at = time.monotonic()

        def _text_runner() -> None:
            prev_silent = getattr(_turn_audio_ctx, "silent", False)
            prev_ctx = getattr(_turn_audio_ctx, "panel_context", None)
            _turn_audio_ctx.silent = True
            _turn_audio_ctx.panel_context = request.context_snapshot
            self._active_panel_context = request.context_snapshot
            try:
                if cancel.is_set():
                    if cb.on_complete is not None:
                        cb.on_complete("", True)
                    return

                has_pending = (
                    self.panel_agent is not None
                    and self.panel_agent.has_pending_confirmation()
                )
                if not has_pending:
                    handled, reply_text = self._run_local_intent_text(
                        cleaned, request.context_snapshot
                    )
                    if handled:
                        if self.panel_brain is not None:
                            self.panel_brain.append_user_message(cleaned)
                            self.panel_brain.append_assistant_text(reply_text)
                        if cb.on_delta is not None and reply_text:
                            cb.on_delta(reply_text)
                        if cb.on_complete is not None:
                            cb.on_complete(reply_text, False)
                        return

                if self.panel_agent is None or self.panel_brain is None:
                    err = "未配置 DEEPSEEK_API_KEY，当前仅支持本地快指令。"
                    if cb.on_error is not None:
                        cb.on_error(err)
                    elif cb.on_delta is not None:
                        cb.on_delta(err)
                    if cb.on_complete is not None:
                        cb.on_complete(err, False)
                    return

                if cb.on_status is not None:
                    cb.on_status("思考中…")

                def _deliver_text(stream, _unused) -> tuple[str, bool]:
                    parts: list[str] = []
                    for piece in stream:
                        if cancel.is_set():
                            return "".join(parts), True
                        parts.append(piece)
                        if cb.on_delta is not None:
                            cb.on_delta(piece)
                    return "".join(parts), False

                def _tool_cb(name: str, result: dict[str, object]) -> None:
                    if cancel.is_set():
                        return
                    if result.get("needs_confirmation") is True and cb.on_confirmation_needed is not None:
                        msg = str(result.get("message") or f"请确认是否执行工具：{name}")
                        cb.on_confirmation_needed(name, msg)
                    if cb.on_tool_event is not None:
                        cb.on_tool_event(name, result)
                    if cb.on_status is not None:
                        labels = {
                            "read_selection": "已读取选区",
                            "get_active_page_context": "已获取当前网页地址",
                            "save_note": "已保存到笔记",
                            "modify_last_note": "已更新笔记",
                            "archive_webpage": "已归档网页" if result.get("ok") else "网页归档失败",
                            "mcp_awr_read_url": "已提取网页正文" if result.get("ok") else "网页提取失败",
                        }
                        if name in labels:
                            cb.on_status(labels[name])

                ctx_note = (
                    request.context_snapshot.to_system_context_note()
                    if request.context_snapshot is not None
                    else ""
                )
                outcome = self.panel_agent.handle_turn(
                    user_text=cleaned,
                    cancel_event=cancel,
                    chunk_mode="raw",
                    speak_stream_fn=_deliver_text,
                    on_tool_event=_tool_cb,
                    output_mode="text",
                    context_note=ctx_note,
                    force_deep_thinking=request.deep_thinking,
                )
                self._panel_last_active_at = time.monotonic()
                if cb.on_complete is not None:
                    cb.on_complete(outcome.spoken_text, outcome.interrupted)
            except Exception as exc:
                err_msg = f"处理失败：{exc}"
                if cb.on_error is not None:
                    cb.on_error(err_msg)
                if cb.on_complete is not None:
                    cb.on_complete(err_msg, False)
            finally:
                _turn_audio_ctx.silent = prev_silent
                _turn_audio_ctx.panel_context = prev_ctx

        if sync:
            _text_runner()
        else:
            threading.Thread(target=_text_runner, daemon=True).start()
        return turn_id

    def speak_text_on_demand(
        self,
        text: str,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Read panel response aloud ONLY when explicitly requested by the user."""
        chunks = prepare_markdown_for_speech(text or "")
        if not chunks or self.tts is None:
            if on_done is not None:
                on_done()
            return
        # Cleanly abort any active panel voice recording so the mic button never gets stuck.
        if self._get_state() == STATE_PANEL_LISTENING:
            self._abort_panel_voice_input()
        with self.state_lock:
            if self._on_demand_panel_speech:
                self._on_demand_panel_speech = False
                self._pause_capture = None
                self._playback_gate.cancel(self._turn_cancel)
        turn_id = self._next_turn_id()
        if turn_id is None:
            if on_done is not None:
                on_done()
            return
        with self.state_lock:
            self._on_demand_panel_speech = True

        def _speak_worker() -> None:
            try:
                cancel = self._cancel_for_turn(turn_id)
                if not self._set_state_for_turn(turn_id, STATE_SPEAKING, "正在朗读…"):
                    return
                out_io = self._output_audio_io(turn_id, local_only=True)
                self.tts.speak_stream(chunks, cancel, audio_io=out_io)
            finally:
                with self.state_lock:
                    if self._turn_id == turn_id:
                        self._on_demand_panel_speech = False
                if self._turn_id == turn_id:
                    self._set_state_for_turn(turn_id, STATE_IDLE)
                if on_done is not None:
                    try:
                        on_done()
                    except Exception:
                        pass

        threading.Thread(target=_speak_worker, daemon=True).start()

    def stop_on_demand_speech(self) -> None:
        with self.state_lock:
            active = self._on_demand_panel_speech
            self._on_demand_panel_speech = False
        if active:
            self._cancel_current_turn()
            self._set_state(STATE_IDLE)

    def _abort_panel_voice_input(self) -> None:
        self._clear_held_listen()
        self._panel_voice_stop.clear()
        _on_t, _on_s, on_done = self._panel_voice_callbacks
        self._panel_voice_callbacks = (None, None, None)
        self.wake.reset()
        self.idle_vad.reset()
        self.vad.reset()
        if on_done is not None:
            try:
                on_done()
            except Exception:
                pass

    def start_panel_voice_input(
        self,
        on_transcript: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Capture one utterance exclusively for QuickPanel without wake word or TTS."""
        self.stop_on_demand_speech()
        # Cancel any active voice turn so old TTS/STT never overlaps panel dictation.
        if self._get_state() in (STATE_THINKING, STATE_SPEAKING, STATE_LISTENING, STATE_DICTATING, STATE_NOTE_CAPTURING):
            self._next_turn_id()
            if self.agent is not None:
                self.agent.discard_pending_confirmation()
        self._clear_held_listen()
        self._clear_wake_probe()
        self._panel_voice_stop.clear()
        self._panel_voice_callbacks = (on_transcript, on_status, on_done)
        self.wake.reset()
        self.idle_vad.reset()
        self.vad.reset()
        self._drain_audio_queue()
        self._set_state(STATE_PANEL_LISTENING, "文字窗语音输入中…")
        if on_status is not None:
            on_status("正在听你说…（说完自动填入输入框）")

    def stop_panel_voice_input(self) -> None:
        if self._get_state() == STATE_PANEL_LISTENING:
            self._panel_voice_stop.set()

    def _finish_panel_voice_text(self, cleaned: str) -> None:
        on_transcript, on_status, on_done = self._panel_voice_callbacks
        self._panel_voice_callbacks = (None, None, None)
        try:
            if cleaned and on_transcript is not None:
                on_transcript(cleaned)
            elif on_status is not None:
                on_status("未识别到有效语音")
        finally:
            self.wake.reset()
            self.idle_vad.reset()
            if self._get_state() == STATE_PANEL_LISTENING:
                self._set_state(STATE_IDLE)
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass

    def _finish_panel_voice_utterance(self, audio: np.ndarray | None) -> None:
        on_transcript, on_status, on_done = self._panel_voice_callbacks
        self._panel_voice_callbacks = (None, None, None)
        try:
            if audio is not None and audio.size >= 1600:
                if on_status is not None:
                    on_status("正在识别语音…")
                text, _stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
                cleaned = strip_wake_prefix(text).strip()
                if cleaned and not _is_vocab_meta_utterance(cleaned) and hasattr(self, "vocab"):
                    try:
                        norm = self.vocab.apply_local_replacements(cleaned)
                        if isinstance(norm, str) and norm:
                            cleaned = norm
                    except Exception:
                        pass
                if cleaned and on_transcript is not None:
                    on_transcript(cleaned)
                elif on_status is not None:
                    on_status("未识别到有效语音")
            elif on_status is not None:
                on_status("未检测到语音")
        except Exception as exc:
            if on_status is not None:
                on_status(f"语音识别失败：{exc}")
        finally:
            self.wake.reset()
            self.idle_vad.reset()
            if self._get_state() == STATE_PANEL_LISTENING:
                self._set_state(STATE_IDLE)
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass

    # --- Public controls for Menu Bar UI ---

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        self._clear_held_listen()
        self._clear_wake_probe()
        self._listening_from_one_breath = False
        if self._idle_preroll is not None:
            self._idle_preroll.clear()
        if muted:
            self.performance.finish("cancelled", self._turn_id)
            self._next_turn_id()
            if self.agent is not None:
                self.agent.discard_pending_confirmation()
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

    def set_direct_barge_in(self, enabled: bool) -> None:
        self.direct_barge_in_enabled = enabled
        self._emit_activity("已开启免唤醒直插话" if enabled else "已关闭免唤醒直插话")

    def set_dictation_polish(self, enabled: bool) -> None:
        self.dictation_polish_enabled = enabled
        self._emit_activity(
            "已开启语音输入润色（DeepSeek）" if enabled else "已关闭语音输入润色（纯本地极速）"
        )

    def set_ready_tone(self, enabled: bool) -> None:
        self.ready_tone_enabled = enabled
        print(f"[State] 开麦提示音已{'开启' if enabled else '关闭'}")
        msg = "已开启开麦提示音" if enabled else "已关闭开麦提示音"
        self._emit_activity(msg)
        self._emit_toast(msg)

    def set_voice(self, voice: str, label: str = "", persist: bool = True) -> None:
        cleaned = voice.strip()
        if not cleaned or cleaned == self.current_voice:
            return
        if self._get_state() in (STATE_SPEAKING, STATE_THINKING):
            self._trigger_barge_in("切换音色", start_listen=False)
        self._discard_pause_capture()
        self.current_voice = cleaned
        if self.tts is not None:
            self.tts.set_voice(cleaned)
            self._discard_bidi_ws()
            self._prewarm_bidi_ws()
        new_cues = VoiceCuePlayer(
            voice=cleaned,
            project_root=self.settings.project_root,
            sample_rate=self.settings.tts_sample_rate,
        )
        self.cues = new_cues
        if self.tts is not None and new_cues.cached_count() < len(VOICE_CUES):
            threading.Thread(
                target=new_cues.ensure_cached,
                args=(self.tts,),
                daemon=True,
            ).start()
        if persist:
            try:
                set_dotenv_value(
                    "DOUBAO_SPEECH_VOICE",
                    cleaned,
                    self.settings.project_root / ".env",
                )
            except OSError as exc:
                print(f"[Voice] 写入 .env 失败: {exc}", flush=True)
        display = label or cleaned
        print(
            f"[Voice] 已切换音色: {cleaned} (缓存 {new_cues.cached_count()}/{len(VOICE_CUES)})",
            flush=True,
        )
        self._emit_activity(f"已切换音色：{display}")
        self._emit_toast(f"音色：{display}")
        play_done()

    def _begin_cue_turn(self, cue_key: str, next_mode: str) -> None:
        turn_id = self._next_turn_id()
        self.performance.begin("wake", turn_id)
        self.worker_thread = threading.Thread(
            target=self._play_cue,
            args=(turn_id, cue_key, next_mode),
            daemon=True,
        )
        self.worker_thread.start()

    def trigger_wake_manual(self) -> None:
        self._clear_wake_probe()
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self._trigger_barge_in("菜单栏手动唤醒", start_listen=True)
            return
        self._warmup_connections()
        self._begin_cue_turn("wake", "listen")

    def trigger_wake_toggle(self) -> None:
        """Toggle handler for Option+Space global hotkey."""
        self._clear_wake_probe()
        state = self._get_state()
        if state == STATE_PANEL_LISTENING:
            self._abort_panel_voice_input()
            self._set_state(STATE_IDLE)
            return
        if state in (STATE_LISTENING, STATE_DICTATING, STATE_NOTE_CAPTURING):
            play_sleep()
            self.performance.finish("cancelled", self._turn_id)
            self._next_turn_id()
            self.wake.reset()
            self._set_state(STATE_IDLE)
            return
        if state in (STATE_SPEAKING, STATE_THINKING):
            self._trigger_barge_in("快捷键打断", start_listen=True)
            return
        self._warmup_connections()
        self._begin_cue_turn("wake", "listen")

    def trigger_dictate_manual(self) -> None:
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self.performance.finish("cancelled", self._turn_id)
        self._begin_cue_turn("dictate_ready", "dictate")

    def trigger_quick_note_manual(self) -> None:
        state = self._get_state()
        if state in (STATE_SPEAKING, STATE_THINKING):
            self.performance.finish("cancelled", self._turn_id)
        self._begin_cue_turn("note_ready", "note")

    def trigger_interrupt_manual(self) -> None:
        state = self._get_state()
        if state == STATE_PANEL_LISTENING:
            self._abort_panel_voice_input()
            self._set_state(STATE_IDLE)
            return
        if state in (
            STATE_SPEAKING,
            STATE_THINKING,
            STATE_LISTENING,
            STATE_DICTATING,
            STATE_NOTE_CAPTURING,
        ):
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

    def _check_idle_wake_fallback(self, audio: np.ndarray) -> None:
        try:
            text, stt_ms = self.stt.transcribe(audio, self.settings.sample_rate)
            if self._get_state() != STATE_IDLE:
                return
            matched, remainder = match_wake_phrase(text)
            if not matched:
                low = text.lower()
                if len(text) <= 12 and any(k in low for k in ("你好", "露", "路", "西", "lucy")):
                    print(f"[Wake:SenseVoice miss | {stt_ms}ms] {text!r}", flush=True)
                return
            print(f"[Wake:SenseVoice | {stt_ms}ms] {text!r}", flush=True)
            self.wake.reset()
            self.idle_vad.reset()
            self._warmup_connections()
            if remainder:
                turn_id = self._begin_thinking_turn("fallback_ready")
                self.worker_thread = threading.Thread(
                    target=self._handle_text_utterance,
                    args=(remainder, turn_id, stt_ms),
                    daemon=True,
                )
                self.worker_thread.start()
            else:
                self._begin_cue_turn("wake", "listen")
        except Exception:
            pass
        finally:
            self._idle_wake_busy = False

    def stop(self) -> None:
        self.performance.finish("cancelled")
        self.stop_event.set()
        self._cancel_current_turn()
        if self.device_gateway is not None:
            self.device_gateway.stop_all_remote_playback()
            self.device_gateway.stop()
        self._discard_bidi_ws()
        self._close_mcp_clients()
        if self.audio_io is not None:
            self.audio_io.stop_tts_playback()

    def _stdin_watcher(self) -> None:
        import sys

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

    def _recover_audio_io(self, reason: str, *, notify_user: bool = False) -> bool:
        old_io = self.audio_io
        self.audio_io = None
        if old_io is not None:
            try:
                old_io.close()
            except Exception:
                pass
        try:
            new_io = create_audio_io(self.settings)
            self.audio_io = new_io
            self._attach_audio_observers()
        except Exception as exc:
            self.audio_io = None
            print(f"[Audio] 音频通道重建失败 ({reason}): {exc}", flush=True)
            return False
        self._clear_held_listen()
        self._clear_wake_probe()
        self._listening_from_one_breath = False
        if self._idle_preroll is not None:
            self._idle_preroll.clear()
        for comp in (self.wake, self.vad, self.dictate_vad, self.barge_vad, self.idle_vad):
            try:
                comp.reset()
            except Exception:
                pass
        if self._get_state() != STATE_MUTED:
            self._set_state(STATE_IDLE)
        print(f"[Audio] 音频通道已恢复 ({reason})", flush=True)
        if notify_user:
            self._emit_activity("音频通道已自动恢复")
            self._emit_toast("音频通道已自动恢复")
        return True

    def run(self, enable_stdin: bool = True) -> None:
        try:
            self.audio_io = create_audio_io(self.settings)
            self._attach_audio_observers()
        except Exception as exc:
            self.audio_io = None
            print(f"[Audio] 启动初始化音频通道失败，将自动重试: {exc}", flush=True)
            self._emit_activity("音频初始化失败，正在重连…")

        print("=" * 56)
        print('Hey Note 已启动（说 "你好露西" 或按 ⌥ Space 唤醒；⌥ D 语音输入）')
        print(f"  音色: {self.current_voice} ({'已就绪' if self.tts else '未配置'})")
        if self._is_neutts():
            tts_mode = f"本地 NeuTTS Mini 1 流式 ({self.settings.neutts_repo})"
        else:
            tts_mode = "双向 WebSocket 增量流式" if self.settings.doubao_use_websocket else "HTTP 原生 PCM 流式"
        print(f"  语音传输: {tts_mode}")
        aec_mode = (
            "硬件级回声消除 (VoiceProcessingIO · 支持免唤醒直插话)"
            if self.aec_active
            else "标准声卡模式 (sounddevice)"
        )
        print(f"  音频通道: {aec_mode}")
        thinking_label = "思考已关" if self.settings.deepseek_disable_thinking else "思考已开"
        brain_status = (
            f"DeepSeek ({self.settings.deepseek_model}, {thinking_label}) 已就绪"
            if self.brain
            else f"DeepSeek ({self.settings.deepseek_model}) 未配置 DEEPSEEK_API_KEY，仅本地快指令可用"
        )
        print(f"  大脑: {brain_status}")
        vocab_src = self.vocab.source_path.name if self.vocab.source_path else "内置默认"
        polish_label = "已开启" if self.dictation_polish_enabled else "已关闭"
        print(f"  听写润色: {polish_label}（词表: {vocab_src}, {len(self.vocab.entries)} 词）")
        note_target_label = "自定义 Obsidian 路径" if self.settings.obsidian_inbox_path else "默认收件箱"
        print(f"  速记输出: {note_target_label}（格式: {self.settings.obsidian_note_format}）")
        print(f"  本地提示语音: {self.cues.cached_count()}/{len(VOICE_CUES)} 条已缓存")
        ext_n = len(self._ext_report.loaded_custom)
        mcp_n = len(self._ext_report.loaded_mcp)
        stt_label = "TinyASR" if isinstance(getattr(self, "stt", None), TinyASRSTT) else "SenseVoice"
        wake_mode = f"多变体 KWS + {stt_label} 兜底" if self.settings.enable_bilingual_wake_fallback else "多变体 KWS"
        print(f"  唤醒模式: {wake_mode}")
        print(f"  自主规划工具: {len(self.registry.names())} 个已注册（扩展: {ext_n}, MCP: {mcp_n}）")
        cmd_src = self.command_table.source_path.name if self.command_table.source_path else "默认"
        print(
            f"  指令表: {cmd_src}（应用 {len(self.command_table.apps)} / "
            f"网址 {len(self.command_table.urls)} / 目录 {len(self.command_table.folders)} / "
            f"动作 {len(self.command_table.actions)}）"
        )
        if self.command_table.errors:
            print(f"  指令表加载告警: {self.command_table.errors}")
        if self.personal_memory:
            trunc_lbl = "，已截断" if self.memory_truncated else ""
            print(f"  个人记忆: {self.memory_path.name} ({len(self.personal_memory)} 字{trunc_lbl})")
        else:
            print("  个人记忆: 未配置")
        print(f"  待触发提醒: {len(self.reminders.list_active())} 条")
        if self.settings.walkie_enabled:
            print(
                f"  硬件网关: UDP {self.settings.walkie_udp_port} / "
                f"WS {self.settings.walkie_ws_port} (移动露西对讲机)"
            )
        if self._ext_report.errors:
            print(f"  扩展加载告警: {self._ext_report.errors}")
        print("=" * 56)

        if self.settings.walkie_enabled:
            try:
                token = ensure_pairing_token(
                    self.settings.project_root, self.settings.walkie_token
                )
                self.device_gateway = DeviceGateway(
                    udp_port=self.settings.walkie_udp_port,
                    ws_port=self.settings.walkie_ws_port,
                    pairing_token=token,
                    get_snapshot=self.get_walkie_snapshot,
                    on_action=self.handle_walkie_action,
                    on_audio=self.handle_walkie_audio,
                    on_offline_recording=self.handle_offline_recording,
                    get_digest=self.get_papercolor_digest,
                    status_file=self.settings.project_root / ".walkie_devices.json",
                )
                self.device_gateway.start()
            except Exception as exc:
                print(f"[Walkie] 网关初始化失败: {exc}", flush=True)
                self.device_gateway = None

        self._emit_state(STATE_IDLE)
        reminder_thread = threading.Thread(target=self._reminder_loop, daemon=True)
        reminder_thread.start()
        if enable_stdin:
            stdin_thread = threading.Thread(target=self._stdin_watcher, daemon=True)
            stdin_thread.start()
        self._warmup_connections()
        if self.tts is not None and self.cues.cached_count() < len(VOICE_CUES):
            threading.Thread(
                target=self.cues.ensure_cached,
                args=(self.tts,),
                daemon=True,
            ).start()

        try:
            consecutive_loop_errors = 0
            audio_outage_active = self.audio_io is None
            last_error_sig = ""
            while not self.stop_event.is_set():
                try:
                    if self.audio_io is None:
                        if self._recover_audio_io("audio_missing", notify_user=audio_outage_active):
                            consecutive_loop_errors = 0
                            audio_outage_active = False
                            last_error_sig = ""
                            continue
                        consecutive_loop_errors += 1
                        if not audio_outage_active:
                            audio_outage_active = True
                            self._emit_activity("音频通道异常，正在自动重连…")
                            self._emit_toast("音频通道异常，正在重连…")
                        backoff = min(15.0, 0.5 * (2 ** min(consecutive_loop_errors - 1, 5)))
                        self.stop_event.wait(backoff)
                        continue
                    chunk = self.audio_io.read_mic_chunk(timeout=0.1)
                    if chunk is None:
                        if self.audio_io.is_stalled(3.5):
                            self.performance.finish("failed")
                            self._next_turn_id()
                            print("[Audio] 检测到音频流中断，正在自动重启音频通道...", flush=True)
                            if self._recover_audio_io("stalled", notify_user=True):
                                consecutive_loop_errors = 0
                                audio_outage_active = False
                                last_error_sig = ""
                            else:
                                audio_outage_active = True
                                consecutive_loop_errors += 1
                                self.stop_event.wait(0.5)
                            continue
                        consecutive_loop_errors = 0
                        last_error_sig = ""
                        if audio_outage_active:
                            audio_outage_active = False
                        continue

                    state = self._get_state()
                    if state == STATE_MUTED:
                        consecutive_loop_errors = 0
                        continue
                    if state == STATE_IDLE:
                        if self._idle_preroll is None:
                            self._idle_preroll = deque(maxlen=12)
                        if self._wake_probe_chunks is not None:
                            self._step_wake_probe(chunk)
                        else:
                            self._idle_preroll.append(chunk)
                            hit = self.wake.accept_chunk(chunk)
                            if hit:
                                print(f"[Wake] 检测到唤醒词: {hit}")
                                self.idle_vad.reset()
                                self._warmup_connections()
                                if self.settings.one_breath_wake_enabled:
                                    probe_vad = (
                                        self.wake_probe_vad
                                        if self.wake_probe_vad is not None
                                        else self.barge_vad
                                    )
                                    probe_vad.reset()
                                    self._wake_probe_pre_chunks = list(self._idle_preroll)
                                    self._idle_preroll.clear()
                                    self._wake_probe_chunks = []
                                    self._wake_probe_checked = 0
                                    self._wake_probe_first_speech = False
                                    self._wake_probe_post_speech = 0
                                    self._wake_probe_max_rms = 0.0
                                else:
                                    self._idle_preroll.clear()
                                    self._begin_cue_turn("wake", "listen")
                            elif self.settings.enable_bilingual_wake_fallback and not self._idle_wake_busy:
                                w_status, w_seg = self.idle_vad.accept_chunk(chunk, initial_timeout=999999.0)
                                if w_status == "utterance" and w_seg is not None and w_seg.size >= 4800:
                                    self._idle_wake_busy = True
                                    threading.Thread(
                                        target=self._check_idle_wake_fallback,
                                        args=(w_seg,),
                                        daemon=True,
                                    ).start()
                    elif state == STATE_LISTENING:
                        if self._force_finish_capture.is_set():
                            self._discard_pause_capture()
                            self._force_finish_capture.clear()
                            utterance = self.vad.flush()
                            if self._held_listen_audio:
                                if utterance is not None and utterance.size >= 1600:
                                    spacer = np.zeros(int(self.settings.sample_rate * 0.15), dtype=np.float32)
                                    merged = np.concatenate([*self._held_listen_audio, spacer, utterance])
                                    self._clear_held_listen()
                                    turn_id = self._begin_thinking_turn("manual_end")
                                    self.worker_thread = threading.Thread(
                                        target=self._handle_utterance,
                                        args=(merged, turn_id),
                                        daemon=True,
                                    )
                                    self.worker_thread.start()
                                else:
                                    held_text = self._held_listen_text
                                    held_ms = self._held_listen_stt_ms
                                    self._clear_held_listen()
                                    turn_id = self._begin_thinking_turn("manual_end")
                                    self.worker_thread = threading.Thread(
                                        target=self._handle_text_utterance,
                                        args=(held_text, turn_id, held_ms),
                                        daemon=True,
                                    )
                                    self.worker_thread.start()
                            elif utterance is not None and utterance.size >= 1600:
                                turn_id = self._begin_thinking_turn("manual_end")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_utterance,
                                    args=(utterance, turn_id),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            else:
                                play_sleep()
                                self.performance.event("manual_end")
                                self.performance.finish("empty", self._turn_id)
                                self._notify_walkie_result("error", "NO SPEECH", 1800)
                                self.wake.reset()
                                self.idle_vad.reset()
                                self._set_state(STATE_IDLE)
                            consecutive_loop_errors = 0
                            continue
                        if self._held_listen_audio:
                            timeout = self.settings.semantic_pause_grace_sec
                        else:
                            timeout = (
                                self.settings.followup_seconds
                                if self.followup_mode
                                else self.settings.initial_listen_timeout
                            )
                        status, utterance = self._accept_capture_audio(chunk, self.vad, timeout, state)
                        if status == "utterance" and utterance is not None:
                            action, cleaned, stt_ms, merged = self._process_listening_segment(
                                utterance, mode=STATE_LISTENING
                            )
                            if action == "hold":
                                self._emit_state(STATE_LISTENING, f"继续说…（{cleaned[-12:]}）")
                                print(
                                    f"[PauseHold #{self._held_listen_extensions}] 未说完 ({cleaned!r})，"
                                    f"延长等待 {self.settings.semantic_pause_grace_sec:.1f}s",
                                    flush=True,
                                )
                            elif action == "dispatch":
                                self._listening_from_one_breath = False
                                turn_id = self._begin_thinking_turn("vad_return")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_text_utterance,
                                    args=(cleaned, turn_id, stt_ms),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            elif action == "fallback_audio" and merged is not None:
                                self._listening_from_one_breath = False
                                turn_id = self._begin_thinking_turn("vad_return")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_utterance,
                                    args=(merged, turn_id),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            else:
                                if self._listening_from_one_breath:
                                    self._listening_from_one_breath = False
                                    print("[Wake:Probe] 连说未包含后续指令，补播唤醒提示音", flush=True)
                                    self._begin_cue_turn("wake", "listen")
                                else:
                                    perf.empty_input()
                                    print(f"[STT {stt_ms}ms] (空内容，回到待机)")
                                    self.wake.reset()
                                    self.idle_vad.reset()
                                    self._set_state(STATE_IDLE)
                        elif status == "timeout":
                            self._listening_from_one_breath = False
                            if self._held_listen_audio:
                                held_text = self._held_listen_text
                                held_ms = self._held_listen_stt_ms
                                self._clear_held_listen()
                                print(f"[PauseHold] 延长等待结束，提交已说内容: {held_text!r}", flush=True)
                                turn_id = self._begin_thinking_turn("vad_return")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_text_utterance,
                                    args=(held_text, turn_id, held_ms),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            else:
                                self.performance.finish("timeout", self._turn_id)
                                if not self.followup_mode:
                                    play_sleep()
                                print("[State] 未检测到说话，回到待机。")
                                self.wake.reset()
                                self.idle_vad.reset()
                                self._set_state(STATE_IDLE)
                    elif state == STATE_DICTATING:
                        if self._force_finish_capture.is_set():
                            self._discard_pause_capture()
                            self._force_finish_capture.clear()
                            utterance = self.dictate_vad.flush()
                            if utterance is not None and utterance.size >= 1600:
                                turn_id = self._begin_thinking_turn("manual_end")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_dictation,
                                    args=(utterance, turn_id),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            else:
                                play_sleep()
                                self.performance.event("manual_end")
                                self.performance.finish("empty", self._turn_id)
                                self._notify_walkie_result("error", "NO SPEECH", 1800)
                                self.wake.reset()
                                self.idle_vad.reset()
                                self._set_state(STATE_IDLE)
                            consecutive_loop_errors = 0
                            continue
                        status, utterance = self._accept_capture_audio(chunk, self.dictate_vad, 10.0, state)
                        if status == "utterance" and utterance is not None:
                            turn_id = self._begin_thinking_turn("vad_return")
                            self.worker_thread = threading.Thread(
                                target=self._handle_dictation,
                                args=(utterance, turn_id),
                                daemon=True,
                            )
                            self.worker_thread.start()
                        elif status == "timeout":
                            self.performance.finish("timeout", self._turn_id)
                            play_sleep()
                            print("[State] 未检测到语音输入，回到待机。")
                            self._emit_activity("语音输入超时")
                            self._notify_walkie_result("error", "NOT TYPED", 1800)
                            self.wake.reset()
                            self.idle_vad.reset()
                            self._set_state(STATE_IDLE)
                    elif state == STATE_NOTE_CAPTURING:
                        if self._force_finish_capture.is_set():
                            self._discard_pause_capture()
                            self._force_finish_capture.clear()
                            utterance = self.dictate_vad.flush()
                            if utterance is not None and utterance.size >= 1600:
                                turn_id = self._begin_thinking_turn("manual_end")
                                self.worker_thread = threading.Thread(
                                    target=self._handle_quick_note_capture,
                                    args=(utterance, turn_id),
                                    daemon=True,
                                )
                                self.worker_thread.start()
                            else:
                                play_sleep()
                                self.performance.event("manual_end")
                                self.performance.finish("empty", self._turn_id)
                                self._notify_walkie_result("error", "NO SPEECH", 1800)
                                self.wake.reset()
                                self.idle_vad.reset()
                                self._set_state(STATE_IDLE)
                            consecutive_loop_errors = 0
                            continue
                        status, utterance = self._accept_capture_audio(chunk, self.dictate_vad, 10.0, state)
                        if status == "utterance" and utterance is not None:
                            turn_id = self._begin_thinking_turn("vad_return")
                            self.worker_thread = threading.Thread(
                                target=self._handle_quick_note_capture,
                                args=(utterance, turn_id),
                                daemon=True,
                            )
                            self.worker_thread.start()
                        elif status == "timeout":
                            self.performance.finish("timeout", self._turn_id)
                            play_sleep()
                            print("[State] 未检测到速记内容，回到待机。")
                            self._emit_activity("语音速记超时")
                            self._notify_walkie_result("error", "NOT SAVED", 2000)
                            self.wake.reset()
                            self.idle_vad.reset()
                            self._set_state(STATE_IDLE)
                    elif state == STATE_PANEL_LISTENING:
                        # Exclusive capture for QuickPanel voice input: KWS & idle_vad paused, zero cues/TTS.
                        if self._panel_voice_stop.is_set():
                            self._panel_voice_stop.clear()
                            utterance = self.vad.flush()
                            if self._held_listen_audio:
                                if utterance is not None and utterance.size >= 1600:
                                    spacer = np.zeros(int(self.settings.sample_rate * 0.15), dtype=np.float32)
                                    merged = np.concatenate([*self._held_listen_audio, spacer, utterance])
                                    self._clear_held_listen()
                                    self._set_state(STATE_IDLE)
                                    threading.Thread(
                                        target=self._finish_panel_voice_utterance,
                                        args=(merged,),
                                        daemon=True,
                                    ).start()
                                else:
                                    held_text = self._held_listen_text
                                    self._clear_held_listen()
                                    self._set_state(STATE_IDLE)
                                    threading.Thread(
                                        target=self._finish_panel_voice_text,
                                        args=(held_text,),
                                        daemon=True,
                                    ).start()
                            else:
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_utterance,
                                    args=(utterance,),
                                    daemon=True,
                                ).start()
                            consecutive_loop_errors = 0
                            continue
                        panel_timeout = (
                            self.settings.semantic_pause_grace_sec
                            if self._held_listen_audio
                            else 10.0
                        )
                        status, utterance = self.vad.accept_chunk(chunk, initial_timeout=panel_timeout)
                        if status == "utterance" and utterance is not None:
                            action, cleaned, _stt_ms, merged = self._process_listening_segment(
                                utterance, mode=STATE_PANEL_LISTENING
                            )
                            if action == "hold":
                                _on_t, on_s, _on_d = self._panel_voice_callbacks
                                if on_s is not None:
                                    try:
                                        on_s("继续说…")
                                    except Exception:
                                        pass
                            elif action == "dispatch":
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_text,
                                    args=(cleaned,),
                                    daemon=True,
                                ).start()
                            elif action == "fallback_audio" and merged is not None:
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_utterance,
                                    args=(merged,),
                                    daemon=True,
                                ).start()
                            else:
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_utterance,
                                    args=(None,),
                                    daemon=True,
                                ).start()
                        elif status == "timeout":
                            if self._held_listen_audio:
                                held_text = self._held_listen_text
                                self._clear_held_listen()
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_text,
                                    args=(held_text,),
                                    daemon=True,
                                ).start()
                            else:
                                self._set_state(STATE_IDLE)
                                threading.Thread(
                                    target=self._finish_panel_voice_utterance,
                                    args=(None,),
                                    daemon=True,
                                ).start()
                    elif state == STATE_THINKING:
                        hit = self.wake.accept_chunk(chunk)
                        if hit:
                            self._trigger_barge_in(f"检测到唤醒词 {hit}")
                    elif state == STATE_SPEAKING:
                        self._handle_speaking_audio(chunk)
                    consecutive_loop_errors = 0
                    last_error_sig = ""
                    if audio_outage_active:
                        audio_outage_active = False
                except Exception as exc:
                    self.performance.finish("failed")
                    self._next_turn_id()
                    consecutive_loop_errors += 1
                    err_sig = f"{type(exc).__name__}:{exc}"
                    if (
                        consecutive_loop_errors <= 3
                        or err_sig != last_error_sig
                        or consecutive_loop_errors % 10 == 0
                    ):
                        print(
                            f"[AudioLoop Error] ({consecutive_loop_errors}) {exc}\n{traceback.format_exc()}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[AudioLoop Error] ({consecutive_loop_errors}) {exc}",
                            flush=True,
                        )
                    last_error_sig = err_sig
                    self._clear_held_listen()
                    self._clear_wake_probe()
                    for comp in (self.wake, self.vad, self.dictate_vad, self.barge_vad, self.idle_vad):
                        try:
                            comp.reset()
                        except Exception:
                            pass
                    if consecutive_loop_errors >= 3:
                        if not audio_outage_active:
                            audio_outage_active = True
                            self._emit_activity("音频通道异常，正在自动重连…")
                            self._emit_toast("音频通道异常，正在重连…")
                        if self._recover_audio_io("loop_error", notify_user=True):
                            consecutive_loop_errors = 0
                            audio_outage_active = False
                            last_error_sig = ""
                            continue
                    if self._get_state() != STATE_MUTED:
                        self._set_state(STATE_IDLE)
                    backoff = min(15.0, 0.25 * (2 ** min(consecutive_loop_errors - 1, 6)))
                    self.stop_event.wait(backoff)
        except KeyboardInterrupt:
            self.performance.finish("cancelled")
            print("\n[Exit] 正在退出 Hey Note...")
        finally:
            self.stop_event.set()
            self._cancel_current_turn()
            if self.audio_io is not None:
                self.audio_io.close()
            if self.brain is not None:
                self.brain.close()
            if self.panel_brain is not None:
                self.panel_brain.close()
            register_offline_tts(None)
            if self.tts is not None:
                self.tts.close()
            offline_tts = getattr(self, "_offline_tts", None)
            if offline_tts is not None and offline_tts is not self.tts:
                offline_tts.close()
            stt_obj = getattr(self, "stt", None)
            if stt_obj is not None and hasattr(stt_obj, "close"):
                stt_obj.close()
            if self.device_gateway is not None:
                self.device_gateway.stop()
            self._close_mcp_clients()
            print("[Exit] 已安全退出。")


def main() -> None:
    settings = Settings.from_env()
    daemon = HeyNoteDaemon(settings)
    daemon.run(enable_stdin=True)


if __name__ == "__main__":
    main()
