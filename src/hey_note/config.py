"""Configuration and safe .env loader for hey-note."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat


SOURCE_ROOT = Path(__file__).resolve().parent.parent.parent
# A local worktree may share the installed models, settings and signed audio bridge.
PROJECT_ROOT = Path(os.environ.get("HEY_NOTE_RUNTIME_ROOT") or SOURCE_ROOT).resolve()
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
DEFAULT_STT_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"

DEFAULT_DOUBAO_BASE_URL = "https://voice.cn-beijing.volces.com"
DEFAULT_DOUBAO_MODEL_ID = "doubao-seed-tts-3.0"
DEFAULT_DOUBAO_VOICE = "multi_female_xiaohe_taiwan_v3_uranus_bigtts"
VOICE_PRESETS: tuple[tuple[str, str], ...] = (
    ("小何 3.0（台湾）", "multi_female_xiaohe_taiwan_v3_uranus_bigtts"),
    ("玲玲 3.0", "multi_female_lingling_v3_uranus_bigtts"),
    ("女声 3.0（jiaochuannv）", "multi_female_jiaochuannv_v3_uranus_bigtts"),
)
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"


DEFAULT_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "Obsidian": (
        "obsidian",
        "opsidian",
        "obsedian",
        "opidia",
        "opidian",
        "obidia",
        "obidian",
        "obsidia",
        "obsid",
        "ob",
        "欧布西迪安",
        "黑曜石",
        "笔记软件",
        "c点儿",
        "c地儿",
        "西点儿",
    ),
    "ChatGPT": (
        "chatgpt",
        "chat gpt",
        "gpt",
        "openai",
    ),
    "Antigravity": (
        "antigravity",
        "anti gravity",
        "anti-gravity",
        "反重力",
        "agy",
    ),
}


def load_dotenv(path: Path = ENV_FILE) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def set_dotenv_value(key: str, value: str, path: Path = ENV_FILE) -> bool:
    """Safely update or append KEY=VALUE in a .env file without touching other lines."""
    clean_key = key.strip()
    clean_val = value.strip()
    if not clean_key:
        return False
    lines: list[str] = []
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            existing_key = stripped.split("=", 1)[0].strip()
            if existing_key == clean_key:
                new_lines.append(f"{clean_key}={clean_val}")
                replaced = True
                continue
        new_lines.append(line)
    if not replaced:
        new_lines.append(f"{clean_key}={clean_val}")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    payload = ("\n".join(new_lines) + "\n").encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    os.chmod(tmp_path, mode)
    tmp_path.replace(path)
    os.environ[clean_key] = clean_val
    return True


def discover_voice_options(
    current_voice: str,
    project_root: Path = PROJECT_ROOT,
) -> list[tuple[str, str]]:
    """Return selectable (label, voice_id) pairs combining presets, cached folders, and current voice."""
    options: list[tuple[str, str]] = list(VOICE_PRESETS)
    seen = {voice_id for _label, voice_id in options}
    cache_root = project_root / "assets" / "voice_cache"
    if cache_root.is_dir():
        for entry in sorted(cache_root.iterdir()):
            if entry.is_dir() and not entry.name.startswith(".") and entry.name not in seen:
                options.append((entry.name, entry.name))
                seen.add(entry.name)
    cur = current_voice.strip()
    if cur and cur not in seen:
        options.append((cur, cur))
    return options


def is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or lowered == "changeme"


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    models_dir: Path = PROJECT_ROOT / "models"
    kws_dir: Path = PROJECT_ROOT / "models" / DEFAULT_KWS_DIR_NAME
    vad_path: Path = PROJECT_ROOT / "models" / "silero_vad.onnx"
    stt_dir: Path = PROJECT_ROOT / "models" / DEFAULT_STT_DIR_NAME
    keywords_file: Path = PROJECT_ROOT / "models" / "hey_note_keywords.txt"

    # Audio parameters
    sample_rate: int = 16000
    chunk_samples: int = 1600  # 100ms at 16kHz
    tts_sample_rate: int = 24000
    vad_threshold: float = 0.55
    vad_min_silence_sec: float = 0.60
    pause_shadow_enabled: bool = False
    semantic_pause_hold_enabled: bool = True
    semantic_pause_grace_sec: float = 1.4
    one_breath_wake_enabled: bool = True
    enable_hardware_aec: bool = True
    enable_bilingual_wake_fallback: bool = True
    barge_in_vad_threshold: float = 0.65
    barge_in_min_rms: float = 0.012
    followup_seconds: float = 8.0
    initial_listen_timeout: float = 6.0
    max_utterance_seconds: float = 20.0

    light_entity_id: str = ""

    # STT provider selection: "sensevoice" (default) or "tinyasr" (local libtinyasr.dylib + zh.tzf)
    stt_provider: str = "sensevoice"
    tinyasr_dir: Path = PROJECT_ROOT / "models" / "tinyasr"
    tinyasr_lang: str = "zh"
    tinyasr_context_words: str = ""
    tinyasr_context_score: float = 0.0
    tinyasr_beam: int = 0

    # TTS provider selection: "doubao" (default cloud) or "neutts" (local NeuTTS Mini 1)
    tts_provider: str = "doubao"
    neutts_repo: str = "neuphonic/neutts-mini-1"
    neutts_language: str = "zh"
    neutts_speaker: str = ""
    neutts_neural_engine: str = "background"

    # Cloud credentials & models (never printed or logged)
    doubao_api_key: str = ""
    doubao_base_url: str = DEFAULT_DOUBAO_BASE_URL
    doubao_model_id: str = DEFAULT_DOUBAO_MODEL_ID
    doubao_voice: str = DEFAULT_DOUBAO_VOICE
    doubao_use_websocket: bool = True

    deepseek_api_key: str = ""
    deepseek_base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    deepseek_model: str = DEFAULT_DEEPSEEK_MODEL
    deepseek_disable_thinking: bool = True

    # Phase 2: dictation polishing, vocabulary, and Obsidian quick notes
    dictation_polish_enabled: bool = True
    dictation_polish_min_chars: int = 8
    ready_tone_enabled: bool = True
    vocabulary_path: Path | None = None
    obsidian_inbox_path: str = ""
    obsidian_quick_note_polish: bool = True
    obsidian_note_format: str = "bullet"
    custom_tools_path: Path | None = None
    memory_path: Path | None = None
    commands_path: Path | None = None
    reminders_path: Path | None = None

    # Dual-modal QuickPanel & AWR/W2K web tools
    panel_hotkey: str = "option+k"
    w2k_output_dir: str = ""
    awr_cli_path: str = ""
    w2k_cli_path: str = ""
    web_proxy_url: str = ""

    # CoreS3 handheld walkie gateway
    walkie_enabled: bool = True
    walkie_udp_port: int = 4215
    walkie_ws_port: int = 8790
    walkie_token: str = ""

    # Extensible app launch aliases: canonical app name -> spoken aliases
    app_aliases: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_APP_ALIASES)
    )

    @property
    def has_doubao_key(self) -> bool:
        return not is_placeholder(self.doubao_api_key)

    @property
    def has_deepseek_key(self) -> bool:
        return not is_placeholder(self.deepseek_api_key)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        load_dotenv(SOURCE_ROOT / ".env.light")
        def _env_float(name: str, default: float) -> float:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        def _env_bool(name: str, default: bool) -> bool:
            raw = os.environ.get(name, "").strip().lower()
            if not raw:
                return default
            return raw not in ("0", "false", "no", "off")

        def _env_int(name: str, default: int) -> int:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError:
                return default

        raw_vocab_path = os.environ.get("VOCABULARY_PATH", "").strip()
        vocab_path = Path(raw_vocab_path).expanduser() if raw_vocab_path else None
        raw_custom_tools_path = os.environ.get("CUSTOM_TOOLS_PATH", "").strip()
        custom_tools_path = Path(raw_custom_tools_path).expanduser() if raw_custom_tools_path else None
        raw_memory_path = os.environ.get("MEMORY_PATH", "").strip()
        memory_path = Path(raw_memory_path).expanduser() if raw_memory_path else None
        raw_commands_path = os.environ.get("COMMANDS_PATH", "").strip()
        commands_path = Path(raw_commands_path).expanduser() if raw_commands_path else None
        raw_reminders_path = os.environ.get("REMINDERS_PATH", "").strip()
        reminders_path = Path(raw_reminders_path).expanduser() if raw_reminders_path else None

        raw_note_fmt = os.environ.get("OBSIDIAN_NOTE_FORMAT", "bullet").strip().lower()
        note_fmt = raw_note_fmt if raw_note_fmt in ("bullet", "heading") else "bullet"

        raw_stt_provider = os.environ.get("STT_PROVIDER", "sensevoice").strip().lower()
        stt_provider = raw_stt_provider if raw_stt_provider in ("sensevoice", "tinyasr") else "sensevoice"
        raw_tinyasr_dir = os.environ.get("TINYASR_DIR", "").strip()
        tinyasr_dir = (
            Path(raw_tinyasr_dir).expanduser()
            if raw_tinyasr_dir
            else PROJECT_ROOT / "models" / "tinyasr"
        )
        raw_tts_provider = os.environ.get("TTS_PROVIDER", "doubao").strip().lower()
        tts_provider = raw_tts_provider if raw_tts_provider in ("doubao", "neutts") else "doubao"
        raw_ne = os.environ.get("NEUTTS_NEURAL_ENGINE", "background").strip().lower()
        neutts_ne = raw_ne if raw_ne in ("off", "background", "on") else "background"

        return cls(
            light_entity_id=os.environ.get("HA_LIGHT_ENTITY_ID", "").strip(),
            vad_threshold=_env_float("VAD_THRESHOLD", 0.55),
            vad_min_silence_sec=_env_float("VAD_MIN_SILENCE_SEC", 0.60),
            pause_shadow_enabled=_env_bool("HEY_NOTE_PAUSE_SHADOW", False),
            semantic_pause_hold_enabled=_env_bool("SEMANTIC_PAUSE_HOLD", True),
            semantic_pause_grace_sec=max(0.4, min(3.0, _env_float("SEMANTIC_PAUSE_GRACE_SEC", 1.4))),
            one_breath_wake_enabled=_env_bool("ONE_BREATH_WAKE_ENABLED", True),
            enable_hardware_aec=_env_bool("ENABLE_HARDWARE_AEC", True),
            enable_bilingual_wake_fallback=_env_bool("ENABLE_BILINGUAL_WAKE_FALLBACK", True),
            barge_in_vad_threshold=_env_float("BARGE_IN_VAD_THRESHOLD", 0.65),
            barge_in_min_rms=_env_float("BARGE_IN_MIN_RMS", 0.012),
            stt_provider=stt_provider,
            tinyasr_dir=tinyasr_dir,
            tinyasr_lang=(os.environ.get("TINYASR_LANG", "zh").strip() or "zh"),
            tinyasr_context_words=os.environ.get("TINYASR_CONTEXT_WORDS", "").strip(),
            tinyasr_context_score=_env_float("TINYASR_CONTEXT_SCORE", 0.0),
            tinyasr_beam=max(0, min(8, _env_int("TINYASR_BEAM", 0))),
            tts_provider=tts_provider,
            neutts_repo=(
                os.environ.get("NEUTTS_REPO", "").strip()
                or "neuphonic/neutts-mini-1"
            ),
            neutts_language=(os.environ.get("NEUTTS_LANGUAGE", "").strip() or "zh"),
            neutts_speaker=os.environ.get("NEUTTS_SPEAKER", "").strip(),
            neutts_neural_engine=neutts_ne,
            doubao_api_key=os.environ.get("DOUBAO_SPEECH_API_KEY", "").strip(),
            doubao_base_url=(
                os.environ.get("DOUBAO_SPEECH_BASE_URL", "").strip()
                or DEFAULT_DOUBAO_BASE_URL
            ),
            doubao_model_id=(
                os.environ.get("DOUBAO_SPEECH_MODEL_ID", "").strip()
                or DEFAULT_DOUBAO_MODEL_ID
            ),
            doubao_voice=(
                os.environ.get("DOUBAO_SPEECH_VOICE", "").strip()
                or DEFAULT_DOUBAO_VOICE
            ),
            doubao_use_websocket=_env_bool("DOUBAO_USE_WEBSOCKET", True),
            deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=(
                os.environ.get("DEEPSEEK_BASE_URL", "").strip()
                or DEFAULT_DEEPSEEK_BASE_URL
            ),
            deepseek_model=(
                os.environ.get("DEEPSEEK_MODEL", "").strip()
                or DEFAULT_DEEPSEEK_MODEL
            ),
            deepseek_disable_thinking=_env_bool("DEEPSEEK_DISABLE_THINKING", True),
            dictation_polish_enabled=_env_bool("DICTATION_POLISH_ENABLED", True),
            dictation_polish_min_chars=max(1, _env_int("DICTATION_POLISH_MIN_CHARS", 8)),
            ready_tone_enabled=_env_bool("READY_TONE_ENABLED", True),
            vocabulary_path=vocab_path,
            obsidian_inbox_path=os.environ.get("OBSIDIAN_INBOX_PATH", "").strip(),
            obsidian_quick_note_polish=_env_bool("OBSIDIAN_QUICK_NOTE_POLISH", True),
            obsidian_note_format=note_fmt,
            custom_tools_path=custom_tools_path,
            memory_path=memory_path,
            commands_path=commands_path,
            reminders_path=reminders_path,
            panel_hotkey=(os.environ.get("PANEL_HOTKEY", "option+k").strip() or "option+k"),
            w2k_output_dir=os.environ.get("W2K_OUTPUT_DIR", "").strip(),
            awr_cli_path=os.environ.get("AWR_CLI_PATH", "").strip(),
            w2k_cli_path=os.environ.get("W2K_CLI_PATH", "").strip(),
            web_proxy_url=os.environ.get("WEB_PROXY_URL", "").strip(),
            walkie_enabled=_env_bool("WALKIE_ENABLED", True),
            walkie_udp_port=max(1, _env_int("WALKIE_UDP_PORT", 4215)),
            walkie_ws_port=max(1, _env_int("WALKIE_WS_PORT", 8790)),
            walkie_token=os.environ.get("WALKIE_PAIRING_TOKEN", "").strip(),
        )
