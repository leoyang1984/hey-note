"""Unified Audio IO abstraction: macOS VoiceProcessingIO AEC bridge + sounddevice fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import queue
import itertools
import struct
import subprocess
import sys
import threading
import time

from collections import deque
from dataclasses import dataclass
import weakref

import numpy as np
import sounddevice as sd

from .config import PROJECT_ROOT, Settings
from .turn_pause import MicSpan

_FRAME_HEADER = struct.Struct("<BI")
_PKT_READY = ord("R")
_PKT_MIC = ord("M")
_PKT_DONE = ord("D")
_PKT_LOG = ord("L")
_CMD_PLAY = ord("P")
_CMD_END = ord("E")
_CMD_STOP = ord("S")
_CMD_QUIT = ord("Q")


def find_audio_bridge_binary(project_root: Path = PROJECT_ROOT) -> Path | None:
    """Prefer the newer bridge binary (allows updating bin/ without re-signing HeyNote.app).
    When timestamps match, prefer the copy signed inside HeyNote.app.
    """
    bundled = project_root / "HeyNote.app" / "Contents" / "MacOS" / "HeyNoteAudioBridge"
    external = project_root / "bin" / "HeyNoteAudioBridge"
    has_bundled = bundled.is_file()
    has_external = external.is_file()
    if has_bundled and has_external:
        try:
            if external.stat().st_mtime > bundled.stat().st_mtime:
                return external
        except OSError:
            pass
        return bundled
    if has_bundled:
        return bundled
    if has_external:
        return external
    return None


@dataclass(frozen=True, slots=True)
class _PositionedMic:
    item: object  # PCM or the existing performance stamp
    span: MicSpan


class BaseAudioIO(ABC):
    aec_enabled: bool = False
    performance = None
    _streams = itertools.count(1)
    _mic_spans = None

    def track_mic_spans(self, recent_chunks: int) -> None:
        self._mic_spans = deque(maxlen=recent_chunks)

    def mic_span(self, chunk: np.ndarray) -> MicSpan | None:
        if self._mic_spans is not None:
            for ref, span in reversed(self._mic_spans):
                if ref() is chunk:
                    return span
        return None

    def _put_mic(self, samples: np.ndarray) -> None:
        monitor = self.performance
        item = samples
        if monitor is not None and monitor.enabled:
            item = monitor.stamp(samples, self._stream_version, self._sample_position)
        if self._mic_spans is not None:
            item = _PositionedMic(item, MicSpan(self._stream_version, self._sample_position))
        self._sample_position += len(samples)
        try:
            self._mic_queue.put_nowait(item)
        except queue.Full:
            try:
                old = self._mic_queue.get_nowait()
                if isinstance(old, _PositionedMic):
                    old = old.item
                if isinstance(old, tuple):
                    monitor.received(old, dropped=True)
                self._mic_queue.put_nowait(item)
            except queue.Empty:
                pass

    def _get_mic(self, timeout):
        item = self._mic_queue.get(timeout=timeout)
        if isinstance(item, _PositionedMic):
            contents = item.item
            chunk = self.performance.received(contents) if isinstance(contents, tuple) else contents
            self._mic_spans.append((weakref.ref(chunk), item.span))
            return chunk
        return self.performance.received(item) if isinstance(item, tuple) else item

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def read_mic_chunk(self, timeout: float = 0.1) -> np.ndarray | None: ...

    @abstractmethod
    def drain_mic_queue(self) -> None: ...

    @abstractmethod
    def begin_tts_playback(self) -> None: ...

    @abstractmethod
    def write_tts_pcm(self, pcm_24k_int16: bytes) -> None: ...

    @abstractmethod
    def finish_tts_playback(self, cancel_event: threading.Event) -> bool: ...

    @abstractmethod
    def stop_tts_playback(self) -> None: ...

    @abstractmethod
    def is_stalled(self, max_idle_sec: float = 3.5) -> bool: ...

    @abstractmethod
    def close(self) -> None: ...


class AECAudioBridge(BaseAudioIO):
    """Spawns native Swift AVAudioEngine VoiceProcessingIO bridge for hardware-level AEC."""

    def __init__(self, binary_path: Path, tts_sample_rate: int = 24000) -> None:
        self._binary_path = binary_path
        self._tts_sample_rate = tts_sample_rate
        self.aec_enabled = True
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self._stream_version = next(self._streams)
        self._sample_position = 0
        self._mic_queue: queue.Queue = queue.Queue(maxsize=200)
        self._ready_event = threading.Event()
        self._first_mic_event = threading.Event()
        self._last_mic_ts = 0.0
        self._playback_done_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stopping = False
        self._last_error = ""

    def _send_cmd(self, cmd_type: int, payload: bytes = b"") -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return
        header = _FRAME_HEADER.pack(cmd_type, len(payload))
        with self._write_lock:
            try:
                proc.stdin.write(header)
                if payload:
                    proc.stdin.write(payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def _read_exact(self, stream, n: int) -> bytes | None:
        if n == 0:
            return b""
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while not self._stopping:
                header = self._read_exact(proc.stdout, _FRAME_HEADER.size)
                if header is None:
                    break
                pkt_type, length = _FRAME_HEADER.unpack(header)
                payload = self._read_exact(proc.stdout, length)
                if payload is None:
                    break
                if pkt_type == _PKT_READY:
                    self._ready_event.set()
                elif pkt_type == _PKT_MIC:
                    samples = np.frombuffer(payload, dtype=np.float32).copy()
                    self._last_mic_ts = time.monotonic()
                    self._first_mic_event.set()
                    self._put_mic(samples)
                elif pkt_type == _PKT_DONE:
                    self._playback_done_event.set()
                elif pkt_type == _PKT_LOG:
                    msg = payload.decode("utf-8", errors="replace").strip()
                    if msg:
                        print(f"[AECBridge] {msg}")
        finally:
            self._playback_done_event.set()

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._last_error = line
                print(f"[AECBridge stderr] {line}")

    def start(self) -> None:
        if not self._binary_path.is_file():
            raise FileNotFoundError(f"Audio bridge binary not found: {self._binary_path}")
        self._stopping = False
        self._ready_event.clear()
        self._first_mic_event.clear()
        self._last_mic_ts = time.monotonic()
        self._playback_done_event.set()
        self._proc = subprocess.Popen(
            [str(self._binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._stderr_thread.start()

        if not self._ready_event.wait(timeout=3.5):
            detail = self._last_error or "timeout waiting for VoiceProcessingIO ready"
            self.close()
            raise RuntimeError(f"AECAudioBridge failed to start: {detail}")

        # Verify actual mic PCM callbacks are flowing before accepting this bridge.
        # Allow 3.5s so an in-process VoiceProcessingIO config_changed restart completes cleanly.
        deadline = time.monotonic() + 3.5
        while not self._first_mic_event.is_set():
            if self._proc is None or self._proc.poll() is not None:
                detail = self._last_error or "AEC bridge exited before delivering mic audio frames"
                self.close()
                raise RuntimeError(f"AECAudioBridge mic stream stalled: {detail}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = self._last_error or "AEC bridge ready but no mic audio frames received"
                self.close()
                raise RuntimeError(f"AECAudioBridge mic stream stalled: {detail}")
            self._first_mic_event.wait(timeout=min(0.1, remaining))

    def is_stalled(self, max_idle_sec: float = 3.5) -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return True
        if self._last_mic_ts <= 0:
            return True
        return (time.monotonic() - self._last_mic_ts) > max_idle_sec

    def read_mic_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self._get_mic(timeout)
        except queue.Empty:
            return None

    def drain_mic_queue(self) -> None:
        while True:
            try:
                self._mic_queue.get_nowait()
            except queue.Empty:
                break

    def begin_tts_playback(self) -> None:
        self._playback_done_event.clear()
        self._playback_until = time.monotonic()

    def write_tts_pcm(self, pcm_24k_int16: bytes) -> None:
        if pcm_24k_int16:
            self._send_cmd(_CMD_PLAY, pcm_24k_int16)
            self._playback_until = max(time.monotonic(), self._playback_until) + (
                len(pcm_24k_int16) / (2 * self._tts_sample_rate)
            )

    def finish_tts_playback(self, cancel_event: threading.Event) -> bool:
        if cancel_event.is_set():
            self.stop_tts_playback()
            return True
        self._send_cmd(_CMD_END)
        deadline = max(time.monotonic(), self._playback_until) + 2.0
        while not self._playback_done_event.is_set():
            if cancel_event.is_set() or time.monotonic() >= deadline:
                self.stop_tts_playback()
                return True
            self._playback_done_event.wait(timeout=0.02)
        return cancel_event.is_set()

    def stop_tts_playback(self) -> None:
        self._playback_done_event.clear()
        self._send_cmd(_CMD_STOP)
        self._playback_done_event.wait(timeout=0.2)

    def close(self) -> None:
        self._stopping = True
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                self._send_cmd(_CMD_QUIT)
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5)
                except Exception:
                    proc.kill()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._proc = None


class SoundDeviceAudioIO(BaseAudioIO):
    """Standard non-AEC fallback using sounddevice input & output streams."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_samples: int = 1600,
        tts_sample_rate: int = 24000,
    ) -> None:
        self._sample_rate = sample_rate
        self._chunk_samples = chunk_samples
        self._tts_sample_rate = tts_sample_rate
        self.aec_enabled = False
        self._stream_version = next(self._streams)
        self._sample_position = 0
        self._mic_queue: queue.Queue = queue.Queue(maxsize=200)
        self._last_mic_ts = 0.0
        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.RawOutputStream | None = None
        self._out_lock = threading.Lock()

    def _mic_cb(self, indata, frames, time_info, status) -> None:
        self._last_mic_ts = time.monotonic()
        chunk = np.copy(indata[:, 0])
        self._put_mic(chunk)

    def start(self) -> None:
        self._last_mic_ts = time.monotonic()
        self._in_stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._chunk_samples,
            callback=self._mic_cb,
        )
        self._in_stream.start()

    def is_stalled(self, max_idle_sec: float = 3.5) -> bool:
        if self._in_stream is None or not self._in_stream.active:
            return True
        if self._last_mic_ts <= 0:
            return True
        return (time.monotonic() - self._last_mic_ts) > max_idle_sec

    def read_mic_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self._get_mic(timeout)
        except queue.Empty:
            return None

    def drain_mic_queue(self) -> None:
        while True:
            try:
                self._mic_queue.get_nowait()
            except queue.Empty:
                break

    def begin_tts_playback(self) -> None:
        with self._out_lock:
            if self._out_stream is not None:
                try:
                    self._out_stream.close()
                except Exception:
                    pass
            self._out_stream = sd.RawOutputStream(
                samplerate=self._tts_sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(self._tts_sample_rate * 0.04),
            )
            self._out_stream.start()

    def write_tts_pcm(self, pcm_24k_int16: bytes) -> None:
        if not pcm_24k_int16:
            return
        with self._out_lock:
            if self._out_stream is not None:
                self._out_stream.write(pcm_24k_int16)

    def finish_tts_playback(self, cancel_event: threading.Event) -> bool:
        with self._out_lock:
            if self._out_stream is not None:
                try:
                    self._out_stream.stop()
                    self._out_stream.close()
                except Exception:
                    pass
                self._out_stream = None
        return cancel_event.is_set()

    def stop_tts_playback(self) -> None:
        with self._out_lock:
            if self._out_stream is not None:
                try:
                    self._out_stream.abort()
                    self._out_stream.close()
                except Exception:
                    pass
                self._out_stream = None

    def close(self) -> None:
        self.stop_tts_playback()
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None


def create_audio_io(settings: Settings) -> BaseAudioIO:
    """Create hardware-AEC audio bridge when enabled and available; else fallback cleanly."""
    if sys.platform == "darwin" and settings.enable_hardware_aec:
        bridge_bin = find_audio_bridge_binary(settings.project_root)
        if bridge_bin is not None:
            for attempt in range(1, 3):
                bridge = AECAudioBridge(bridge_bin, tts_sample_rate=settings.tts_sample_rate)
                try:
                    bridge.start()
                    print(f"[Audio] 硬件级回声消除已启用 ({bridge_bin.name})")
                    return bridge
                except Exception as exc:
                    print(
                        f"[Audio] 硬件 AEC 第 {attempt} 次启动失败 ({exc})"
                        + ("，等待 CoreAudio 释放后重试…" if attempt == 1 else "，自动回退至标准声卡模式。")
                    )
                    if attempt == 1:
                        time.sleep(0.8)
        else:
            print("[Audio] 未找到 HeyNoteAudioBridge，自动使用标准声卡模式。")

    fallback = SoundDeviceAudioIO(
        sample_rate=settings.sample_rate,
        chunk_samples=settings.chunk_samples,
        tts_sample_rate=settings.tts_sample_rate,
    )
    fallback.start()
    return fallback
