"""Local LAN UDP discovery + WebSocket control gateway for the CoreS3 walkie handheld."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any
import zlib

import numpy as np

from .audio_bridge import BaseAudioIO
from .config import is_placeholder

DISCOVER_REQUEST = "HEYNOTE_WALKIE_DISCOVER_V1"
DISCOVER_REPLY_PREFIX = "HEYNOTE_WALKIE_BRIDGE_V1"
PROTOCOL_VERSION = "0.2.0"
_HELLO_TIMEOUT_SEC = 5.0
_MAX_AUDIO_UPLOAD_BYTES = 1_120_000  # ~35s @ 16kHz mono int16
_MAX_OFFLINE_UPLOAD_BYTES = 64 * 1024 * 1024  # 64 MB (~35 min @ 16kHz mono int16)
_LABEL_SAFE_RE = re.compile(r"[^A-Z0-9 \-\.]")


def resample_24k_to_16k_int16(pcm_24k: bytes) -> bytes:
    """Resample mono int16 LE PCM from 24 kHz to 16 kHz for the CoreS3 speaker."""
    if len(pcm_24k) < 2:
        return b""
    if len(pcm_24k) % 2:
        pcm_24k = pcm_24k[:-1]
    src = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
    n_src = src.size
    if n_src == 0:
        return b""
    n_dst = max(1, int(round(n_src * 2.0 / 3.0)))
    if n_dst == n_src:
        return pcm_24k
    x_src = np.arange(n_src, dtype=np.float32)
    x_dst = np.linspace(0.0, float(n_src - 1), num=n_dst, dtype=np.float32)
    dst = np.interp(x_dst, x_src, src)
    return np.clip(dst, -32768.0, 32767.0).astype(np.int16).tobytes()


class WalkieRemoteAudioIO(BaseAudioIO):
    """Streams TTS/cue PCM downlink to one connected CoreS3 walkie handset."""

    aec_enabled = False
    _TX_CHUNK_BYTES = 4096  # 128ms @ 16kHz mono int16
    _TX_PACE_SEC = 0.032    # ~128 KB/s (~4x realtime) to avoid flooding ESP32 lwIP

    def __init__(self, gateway: "DeviceGateway", ws: Any) -> None:
        self._gateway = gateway
        self._ws = ws
        self._done_event = threading.Event()
        self._playback_until = 0.0
        self._stream_start_mono = 0.0
        self._total_sent_bytes = 0
        self._stopped = False
        self._active = False
        self._tx_buf = bytearray()
        self._lock = threading.Lock()

    def start(self) -> None:
        return None

    def read_mic_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        return None

    def drain_mic_queue(self) -> None:
        return None

    def begin_tts_playback(self) -> None:
        with self._lock:
            self._done_event.clear()
            now = time.monotonic()
            self._playback_until = now
            self._stream_start_mono = now
            self._total_sent_bytes = 0
            self._stopped = False
            self._active = True
            self._tx_buf.clear()
            self._gateway.send_json_to(
                self._ws,
                {"type": "audio.out.start", "sample_rate": 16000},
            )

    def write_tts_pcm(self, pcm_24k_int16: bytes) -> None:
        with self._lock:
            if self._stopped or not self._active:
                return
        pcm_16k = resample_24k_to_16k_int16(pcm_24k_int16)
        if not pcm_16k:
            return
        frames_to_send: list[bytes] = []
        with self._lock:
            if self._stopped or not self._active:
                return
            self._tx_buf.extend(pcm_16k)
            while len(self._tx_buf) >= self._TX_CHUNK_BYTES:
                frames_to_send.append(bytes(self._tx_buf[: self._TX_CHUNK_BYTES]))
                del self._tx_buf[: self._TX_CHUNK_BYTES]
        for frame in frames_to_send:
            with self._lock:
                if self._stopped:
                    return
                self._total_sent_bytes += len(frame)
                self._playback_until = max(time.monotonic(), self._playback_until) + len(frame) / 32000
                self._gateway.send_binary_to(self._ws, frame, pace_sec=self._TX_PACE_SEC)

    def finish_tts_playback(self, cancel_event: threading.Event) -> bool:
        if cancel_event.is_set():
            self.stop_tts_playback()
            return True
        tail = b""
        with self._lock:
            if self._stopped:
                self._active = False
                self._tx_buf.clear()
                return True
            if self._tx_buf:
                even_len = len(self._tx_buf) & ~1
                if even_len > 0:
                    tail = bytes(self._tx_buf[:even_len])
                self._tx_buf.clear()
            if tail:
                self._total_sent_bytes += len(tail)
                self._gateway.send_binary_to(self._ws, tail, pace_sec=0.0)
            self._gateway.send_json_to(self._ws, {"type": "audio.out.end"})
            expected_end = self._stream_start_mono + self._total_sent_bytes / 32000.0
            deadline = max(time.monotonic(), self._playback_until + len(tail) / 32000.0, expected_end) + 8.0
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                self.stop_tts_playback()
                return True
            if self._done_event.wait(timeout=0.05):
                with self._lock:
                    was_stopped = self._stopped
                    self._active = False
                return was_stopped
        self.stop_tts_playback()
        return True

    def stop_tts_playback(self) -> None:
        with self._lock:
            was_active = self._active
            self._stopped = True
            self._active = False
            self._tx_buf.clear()
            self._done_event.set()
            if was_active:
                self._gateway.clear_pending_binary_and_send_json(
                    self._ws, {"type": "audio.out.stop"}
                )

    def mark_playback_done(self) -> None:
        self._done_event.set()

    def is_stalled(self, max_idle_sec: float = 3.5) -> bool:
        return False

    def close(self) -> None:
        self.stop_tts_playback()


def ensure_pairing_token(project_root: Path, configured_token: str = "") -> str:
    """Return configured token or load/generate a persistent local 0600 token file."""
    cleaned = configured_token.strip()
    if cleaned and not is_placeholder(cleaned):
        return cleaned
    token_path = project_root / ".walkie_token"
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing
    token = secrets.token_hex(24)  # 48 hex chars
    tmp_path = token_path.with_suffix(".walkie_token.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp_path, token_path)
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass
    return token


def format_confirm_label(tool_name: str) -> str:
    """Format a crisp <=12-char ASCII label for the 320x240 confirm shield."""
    raw = (tool_name or "").strip()
    low = raw.lower()
    if low.startswith("mcp_"):
        return "MCP · RUN"
    if low.startswith("custom_") or low.startswith("run_"):
        return "CMD · RUN"
    sanitized = _LABEL_SAFE_RE.sub(" ", raw.upper())
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    if not sanitized:
        return "ACTION"
    return sanitized[:11].strip()


def local_tz_offset_sec() -> int:
    """Return the local timezone offset from UTC in seconds."""
    offset = datetime.now().astimezone().utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def build_state_snapshot(
    state: str,
    mode: str = "chat",
    deep_thinking: bool = False,
    confirm: dict[str, object] | None = None,
    reminder_count: int = 0,
    next_reminder_min: int | None = None,
    reminder_due: dict[str, object] | None = None,
    epoch: int | None = None,
    tz_offset: int | None = None,
) -> dict[str, object]:
    """Build the compact JSON state payload pushed to the CoreS3 device."""
    confirm_payload: dict[str, object] | None = None
    if confirm is not None:
        raw_name = str(confirm.get("tool_name") or confirm.get("label") or "")
        label = str(confirm["label"]) if "label" in confirm and "tool_name" not in confirm else format_confirm_label(raw_name)
        confirm_payload = {
            "label": label,
            "remaining_sec": max(0, int(confirm.get("remaining_sec") or 0)),
        }

    due_payload: dict[str, object] | None = None
    if reminder_due is not None:
        due_payload = {
            "id": str(reminder_due.get("id") or ""),
            "time": str(reminder_due.get("time") or ""),
        }

    norm_mode = "note" if mode == "note" else "chat"
    return {
        "type": "state.snapshot",
        "state": str(state or "IDLE"),
        "mode": norm_mode,
        "deep_thinking": bool(deep_thinking),
        "confirm": confirm_payload,
        "reminder_count": max(0, int(reminder_count)),
        "next_reminder_min": int(next_reminder_min) if next_reminder_min is not None else None,
        "reminder_due": due_payload,
        "epoch": int(time.time()) if epoch is None else int(epoch),
        "tz_offset": local_tz_offset_sec() if tz_offset is None else int(tz_offset),
    }


def _infer_device_kind(device_id: str, raw_kind: object = None) -> str:
    kind = str(raw_kind or "").strip().lower()
    if kind in ("papercolor", "watch"):
        return kind
    return "papercolor" if "papercolor" in (device_id or "").lower() else "watch"


class _DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, ws_port_getter: Callable[[], int]) -> None:
        self._ws_port_getter = ws_port_getter
        self._transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            text = data.decode("utf-8", errors="ignore").strip()
        except Exception:
            return
        if text != DISCOVER_REQUEST:
            return
        if self._transport is not None:
            reply = f"{DISCOVER_REPLY_PREFIX} {self._ws_port_getter()}".encode("utf-8")
            try:
                self._transport.sendto(reply, addr)
            except OSError:
                pass


class DeviceGateway:
    """Thread-safe UDP discovery + authenticated WebSocket gateway for CoreS3 walkie."""

    def __init__(
        self,
        udp_port: int,
        ws_port: int,
        pairing_token: str,
        get_snapshot: Callable[[], dict[str, object]],
        on_action: Callable[[str, dict[str, object]], None],
        on_audio: Callable[[np.ndarray, str, BaseAudioIO], None] | None = None,
        on_offline_recording: Callable[[dict[str, object], Path], dict[str, object]] | None = None,
        get_digest: Callable[[str], dict[str, object]] | None = None,
        status_file: Path | None = None,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self.udp_port = udp_port
        self.ws_port = ws_port
        self._pairing_token = pairing_token
        self._get_snapshot = get_snapshot
        self._on_action = on_action
        self._on_audio = on_audio
        self._on_offline_recording = on_offline_recording
        self._get_digest = get_digest
        self._status_file = Path(status_file) if status_file is not None else None
        self.bind_host = bind_host

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._clients: set[Any] = set()
        self._remote_ios: dict[Any, WalkieRemoteAudioIO] = {}
        self._send_queues: dict[Any, asyncio.Queue[tuple[str | bytes, float] | None]] = {}
        self._writer_tasks: dict[Any, asyncio.Task[Any]] = {}
        self._device_sockets: dict[str, Any] = {}
        self._device_info: dict[str, dict[str, Any]] = {}
        self._clients_lock = threading.Lock()
        self._status_write_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._start_error: Exception | None = None
        self._bound_udp_port: int = udp_port
        self._bound_ws_port: int = ws_port
        self.last_device_telemetry: dict[str, object] = {}
        self._last_caption: tuple[str, str] | None = None

    @property
    def bound_udp_port(self) -> int:
        return self._bound_udp_port

    @property
    def bound_ws_port(self) -> int:
        return self._bound_ws_port

    @property
    def connected_count(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    @property
    def start_error(self) -> Exception | None:
        return self._start_error

    def start(self, wait_timeout: float = 3.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return self._start_error is None
        self._ready_event.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run_loop, name="WalkieGateway", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=wait_timeout)
        return self._start_error is None

    def stop(self) -> None:
        loop = self._loop
        stop_ev = self._stop_event
        if loop is not None and stop_ev is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop_ev.set)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None

    def broadcast_state(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        if self.connected_count == 0:
            return
        try:
            loop.call_soon_threadsafe(self._schedule_broadcast)
        except RuntimeError:
            pass

    def send_result(self, kind: str, label: str, duration_ms: int = 2400) -> None:
        """Broadcast a short visual confirmation overlay (ok/error) to connected handhelds."""
        self._last_caption = None
        loop = self._loop
        if loop is None or loop.is_closed() or self.connected_count == 0:
            return
        norm_kind = "ok" if str(kind).strip().lower() == "ok" else "error"
        clean_label = _LABEL_SAFE_RE.sub(" ", str(label or "").upper())
        clean_label = re.sub(r"\s+", " ", clean_label).strip()[:14] or (
            "OK" if norm_kind == "ok" else "ERROR"
        )
        dur = max(500, min(5000, int(duration_ms)))
        payload = json.dumps(
            {
                "type": "bridge.result",
                "kind": norm_kind,
                "label": clean_label,
                "duration_ms": dur,
            },
            ensure_ascii=False,
        )
        try:
            loop.call_soon_threadsafe(self._schedule_raw_broadcast, payload)
        except RuntimeError:
            pass

    def clear_caption_cache(self) -> None:
        """Reset caption deduplication so the next turn re-emits repeated short phrases."""
        self._last_caption = None

    def send_caption(self, role: str, text: str) -> None:
        """Broadcast optional live transcript/reply caption to display-capable handhelds."""
        loop = self._loop
        if loop is None or loop.is_closed() or self.connected_count == 0:
            return
        norm_role = role if role in ("user", "assistant", "status") else "status"
        raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        clean = re.sub(r"[ \t]+", " ", raw)
        clean = re.sub(r" *\n+ *", "\n", clean).strip()[:600]
        if not clean:
            return
        key = (norm_role, clean)
        if self._last_caption == key:
            return
        self._last_caption = key
        payload = json.dumps(
            {"type": "bridge.caption", "role": norm_role, "text": clean},
            ensure_ascii=False,
        )
        try:
            loop.call_soon_threadsafe(self._schedule_raw_broadcast, payload)
        except RuntimeError:
            pass

    def _schedule_raw_broadcast(self, payload: str) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        with self._clients_lock:
            clients = list(self._clients)
        for ws in clients:
            self._enqueue_on_loop(ws, payload, 0.0)

    def _enqueue_on_loop(self, ws: Any, payload: str | bytes, pace_sec: float = 0.0) -> None:
        with self._clients_lock:
            q = self._send_queues.get(ws)
        if q is not None:
            q.put_nowait((payload, pace_sec))

    def _clear_binary_and_enqueue_on_loop(self, ws: Any, payload: str) -> None:
        with self._clients_lock:
            q = self._send_queues.get(ws)
        if q is None:
            return
        kept: list[tuple[str | bytes, float] | None] = []
        while True:
            try:
                item = q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None or not isinstance(item[0], (bytes, bytearray)):
                kept.append(item)
        for item in kept:
            q.put_nowait(item)
        q.put_nowait((payload, 0.0))

    def send_json_to(self, ws: Any, obj: dict[str, object]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        payload = json.dumps(obj, ensure_ascii=False)
        try:
            loop.call_soon_threadsafe(self._enqueue_on_loop, ws, payload, 0.0)
        except RuntimeError:
            pass

    def send_binary_to(self, ws: Any, data: bytes, pace_sec: float = 0.0) -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or not data:
            return
        try:
            loop.call_soon_threadsafe(self._enqueue_on_loop, ws, data, pace_sec)
        except RuntimeError:
            pass

    def clear_pending_binary_and_send_json(self, ws: Any, obj: dict[str, object]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        payload = json.dumps(obj, ensure_ascii=False)
        try:
            loop.call_soon_threadsafe(self._clear_binary_and_enqueue_on_loop, ws, payload)
        except RuntimeError:
            pass

    def _write_devices_snapshot(self, running: bool = True) -> None:
        if self._status_file is None:
            return
        with self._clients_lock:
            devices = (
                sorted(
                    (dict(info) for info in self._device_info.values()),
                    key=lambda d: (str(d.get("kind") or ""), str(d.get("device_id") or "")),
                )
                if running
                else []
            )
        payload = {
            "updated_at": round(time.time(), 2),
            "running": bool(running),
            "ws_port": self._bound_ws_port,
            "udp_port": self._bound_udp_port,
            "devices": devices,
        }
        tmp = self._status_file.with_suffix(self._status_file.suffix + ".tmp")
        with self._status_write_lock:
            try:
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self._status_file)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _detach_client(self, ws: Any, device_id: str | None = None) -> tuple[WalkieRemoteAudioIO | None, asyncio.Queue[tuple[str | bytes, float] | None] | None, asyncio.Task[Any] | None]:
        removed_info = False
        with self._clients_lock:
            self._clients.discard(ws)
            rio = self._remote_ios.pop(ws, None)
            q = self._send_queues.pop(ws, None)
            task = self._writer_tasks.pop(ws, None)
            if device_id is not None and self._device_sockets.get(device_id) is ws:
                self._device_sockets.pop(device_id, None)
                removed_info = self._device_info.pop(device_id, None) is not None
        if removed_info:
            self._write_devices_snapshot(running=True)
        if rio is not None:
            rio.mark_playback_done()
        return rio, q, task

    async def _close_replaced_socket(
        self,
        old_ws: Any,
        q: asyncio.Queue[tuple[str | bytes, float] | None] | None,
        task: asyncio.Task[Any] | None,
    ) -> None:
        if q is not None:
            q.put_nowait(None)
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await old_ws.close(code=1000, reason="Replaced by new connection")
        except Exception:
            pass

    async def _client_writer_loop(
        self,
        ws: Any,
        q: asyncio.Queue[tuple[str | bytes, float] | None],
        device_id: str,
    ) -> None:
        try:
            while True:
                item = await q.get()
                if item is None:
                    return
                payload, pace_sec = item
                await ws.send(payload)
                if pace_sec > 0.0:
                    await asyncio.sleep(pace_sec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[Walkie] 写入客户端失败 ({device_id}): {type(exc).__name__}", flush=True)
            self._detach_client(ws, device_id)
            try:
                await ws.close()
            except Exception:
                pass

    def stop_all_remote_playback(self) -> None:
        with self._clients_lock:
            ios = list(self._remote_ios.values())
        for rio in ios:
            rio.stop_tts_playback()

    def _schedule_broadcast(self) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        with self._clients_lock:
            clients = list(self._clients)
        if not clients:
            return
        try:
            snapshot = self._get_snapshot()
        except Exception as exc:
            print(f"[Walkie] 构建状态快照失败: {exc}", flush=True)
            return
        payload = json.dumps(snapshot, ensure_ascii=False)
        for ws in clients:
            self._enqueue_on_loop(ws, payload, 0.0)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except Exception as exc:
            self._start_error = exc
            print(f"[Walkie] 网关启动失败: {exc}", flush=True)
            self._ready_event.set()
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            self._loop = None

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        stop_ev = asyncio.Event()
        self._stop_event = stop_ev
        loop = asyncio.get_running_loop()

        udp_transport = None
        ws_server = None
        tick_task = None
        try:
            ws_server = await serve(
                self._handle_ws_client,
                self.bind_host,
                self.ws_port,
                ping_interval=None,
                max_size=262144,
            )
            if ws_server.sockets:
                self._bound_ws_port = int(ws_server.sockets[0].getsockname()[1])

            udp_transport, _ = await loop.create_datagram_endpoint(
                lambda: _DiscoveryProtocol(lambda: self._bound_ws_port),
                local_addr=(self.bind_host, self.udp_port),
                allow_broadcast=True,
            )
            sock = udp_transport.get_extra_info("socket")
            if sock is not None:
                self._bound_udp_port = int(sock.getsockname()[1])

            tick_task = asyncio.create_task(self._tick_loop(stop_ev))
            print(
                f"[Walkie] 设备网关已启动: UDP {self._bound_udp_port} / WS {self._bound_ws_port}",
                flush=True,
            )
            self._ready_event.set()
            self._write_devices_snapshot(running=True)
            await stop_ev.wait()
        except Exception as exc:
            self._start_error = exc
            print(f"[Walkie] 网关启动失败: {exc}", flush=True)
            self._ready_event.set()
        finally:
            if tick_task is not None:
                tick_task.cancel()
                try:
                    await tick_task
                except asyncio.CancelledError:
                    pass
            with self._clients_lock:
                clients = list(self._clients)
                queues = list(self._send_queues.values())
                tasks = list(self._writer_tasks.values())
                self._clients.clear()
                self._remote_ios.clear()
                self._send_queues.clear()
                self._writer_tasks.clear()
                self._device_sockets.clear()
                self._device_info.clear()
            self._write_devices_snapshot(running=False)
            for q in queues:
                q.put_nowait(None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for ws in clients:
                try:
                    await ws.close()
                except Exception:
                    pass
            if udp_transport is not None:
                udp_transport.close()
            if ws_server is not None:
                ws_server.close()
                await ws_server.wait_closed()

    async def _tick_loop(self, stop_ev: asyncio.Event) -> None:
        last_flush = time.monotonic()
        while not stop_ev.is_set():
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=1.0)
                return
            except asyncio.TimeoutError:
                pass
            if time.monotonic() - last_flush >= 5.0:
                last_flush = time.monotonic()
                self._write_devices_snapshot(running=True)
            if self.connected_count == 0:
                continue
            try:
                snapshot = self._get_snapshot()
            except Exception:
                continue
            needs_tick = (
                snapshot.get("confirm") is not None
                or snapshot.get("reminder_due") is not None
                or int(snapshot.get("reminder_count") or 0) > 0
            )
            if needs_tick:
                payload = json.dumps(snapshot, ensure_ascii=False)
                with self._clients_lock:
                    clients = list(self._clients)
                for ws in clients:
                    self._enqueue_on_loop(ws, payload, 0.0)

    async def _handle_ws_client(self, ws: Any) -> None:
        remote = getattr(ws, "remote_address", ("unknown", 0))
        authed = False
        device_id = "unknown"
        disconnect_reason = ""
        writer_task: asyncio.Task[Any] | None = None
        send_q: asyncio.Queue[tuple[str | bytes, float] | None] | None = None
        try:
            raw_hello = await asyncio.wait_for(ws.recv(), timeout=_HELLO_TIMEOUT_SEC)
            if not isinstance(raw_hello, str):
                await ws.close(code=1008, reason="Pairing required")
                return
            hello = json.loads(raw_hello)
            if hello.get("type") != "device.hello":
                await ws.close(code=1008, reason="Pairing required")
                return
            provided = str(hello.get("token") or "")
            if not hmac.compare_digest(provided, self._pairing_token):
                print(f"[Walkie] 拒绝未授权连接: {remote}", flush=True)
                await ws.close(code=1008, reason="Pairing required")
                return

            authed = True
            device_id = str(hello.get("device_id") or "cores3")
            device_kind = _infer_device_kind(device_id, hello.get("kind"))
            device_ip = str(remote[0]) if isinstance(remote, (tuple, list)) and remote else str(remote or "")
            conn_now = round(time.time(), 2)
            remote_io = WalkieRemoteAudioIO(self, ws)
            recording_intent: str | None = None
            audio_buf = bytearray()
            offline_upload: dict[str, Any] | None = None

            old_ws = None
            old_q = None
            old_task = None
            send_q = asyncio.Queue()
            writer_task = asyncio.create_task(self._client_writer_loop(ws, send_q, device_id))
            with self._clients_lock:
                prev = self._device_sockets.get(device_id)
                if prev is not None and prev is not ws:
                    old_ws = prev
                    self._clients.discard(prev)
                    old_rio = self._remote_ios.pop(prev, None)
                    old_q = self._send_queues.pop(prev, None)
                    old_task = self._writer_tasks.pop(prev, None)
                    if old_rio is not None:
                        old_rio.mark_playback_done()
                self._clients.add(ws)
                self._remote_ios[ws] = remote_io
                self._send_queues[ws] = send_q
                self._writer_tasks[ws] = writer_task
                self._device_sockets[device_id] = ws
                self._device_info[device_id] = {
                    "device_id": device_id,
                    "kind": device_kind,
                    "ip": device_ip,
                    "battery": None,
                    "charging": None,
                    "rssi": None,
                    "connected_at": conn_now,
                    "last_seen": conn_now,
                    "offline_synced_today": 0,
                }
            self._write_devices_snapshot(running=True)
            if old_ws is not None:
                print(f"[Walkie] 驱逐同设备旧连接: {device_id}", flush=True)
                asyncio.create_task(self._close_replaced_socket(old_ws, old_q, old_task))
            print(f"[Walkie] 设备已连接: {device_id} ({remote})", flush=True)

            self._enqueue_on_loop(
                ws,
                json.dumps(
                    {
                        "type": "bridge.hello",
                        "version": PROTOCOL_VERSION,
                        "epoch": int(time.time()),
                        "tz_offset": local_tz_offset_sec(),
                    },
                    ensure_ascii=False,
                ),
                0.0,
            )
            try:
                initial_snapshot = self._get_snapshot()
                self._enqueue_on_loop(ws, json.dumps(initial_snapshot, ensure_ascii=False), 0.0)
            except Exception as exc:
                print(f"[Walkie] 发送初始快照失败: {exc}", flush=True)

            async for raw in ws:
                if isinstance(raw, bytes):
                    if offline_upload is not None:
                        fh = offline_upload["fh"]
                        if offline_upload["bytes"] + len(raw) <= _MAX_OFFLINE_UPLOAD_BYTES:
                            fh.write(raw)
                            offline_upload["bytes"] += len(raw)
                            offline_upload["crc"] = zlib.crc32(raw, offline_upload["crc"])
                        else:
                            offline_upload["overflow"] = True
                        continue
                    if recording_intent is not None and len(audio_buf) < _MAX_AUDIO_UPLOAD_BYTES:
                        remaining = _MAX_AUDIO_UPLOAD_BYTES - len(audio_buf)
                        audio_buf.extend(raw[:remaining])
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                msg_type = msg.get("type")
                if msg_type == "device.ping":
                    ping_now = round(time.time(), 2)
                    self.last_device_telemetry = {
                        "device_id": device_id,
                        "battery": msg.get("battery"),
                        "rssi": msg.get("rssi"),
                        "charging": msg.get("charging"),
                        "updated_at": ping_now,
                    }
                    with self._clients_lock:
                        info = self._device_info.get(device_id)
                        if info is not None:
                            info["battery"] = msg.get("battery")
                            info["rssi"] = msg.get("rssi")
                            info["charging"] = msg.get("charging")
                            info["last_seen"] = ping_now
                    self._write_devices_snapshot(running=True)
                    self._enqueue_on_loop(
                        ws,
                        json.dumps(
                            {
                                "type": "bridge.pong",
                                "epoch": int(time.time()),
                                "tz_offset": local_tz_offset_sec(),
                            },
                            ensure_ascii=False,
                        ),
                        0.0,
                    )
                elif msg_type == "device.action":
                    action = str(msg.get("action") or "").strip()
                    payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
                    if action:
                        threading.Thread(
                            target=self._safe_dispatch_action,
                            args=(action, payload),
                            daemon=True,
                        ).start()
                elif msg_type == "device.audio.start":
                    recording_intent = str(msg.get("intent") or "chat").strip().lower()
                    if recording_intent not in ("chat", "note", "dictate"):
                        recording_intent = "chat"
                    audio_buf.clear()
                    remote_io.stop_tts_playback()
                    print(f"[Walkie] 机身开始收音: intent={recording_intent}", flush=True)
                elif msg_type == "device.audio.cancel":
                    recording_intent = None
                    audio_buf.clear()
                    print("[Walkie] 机身取消收音", flush=True)
                elif msg_type == "device.audio.end":
                    intent = recording_intent or "chat"
                    recording_intent = None
                    pcm = bytes(audio_buf)
                    audio_buf.clear()
                    if len(pcm) % 2:
                        pcm = pcm[:-1]
                    audio_np = (
                        np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if pcm
                        else np.zeros(0, dtype=np.float32)
                    )
                    print(
                        f"[Walkie] 机身收音完成: intent={intent}, samples={audio_np.size}",
                        flush=True,
                    )
                    if self._on_audio is not None:
                        threading.Thread(
                            target=self._safe_dispatch_audio,
                            args=(audio_np, intent, remote_io),
                            daemon=True,
                        ).start()
                elif msg_type == "device.audio.done":
                    remote_io.mark_playback_done()
                elif msg_type == "digest.request":
                    slot = str(msg.get("slot") or "").strip()
                    digest_payload: dict[str, object] = {
                        "type": "bridge.digest",
                        "slot": slot,
                        "lines": [],
                        "synced_today": 0,
                        "epoch": int(time.time()),
                        "tz_offset": local_tz_offset_sec(),
                    }
                    if self._get_digest is not None:
                        try:
                            got = self._get_digest(slot)
                            if isinstance(got, dict):
                                digest_payload.update(got)
                                digest_payload["type"] = "bridge.digest"
                                digest_payload.setdefault("epoch", int(time.time()))
                                digest_payload.setdefault("tz_offset", local_tz_offset_sec())
                        except Exception as exc:
                            print(f"[Walkie] 生成摘要失败: {exc}", flush=True)
                    self._enqueue_on_loop(ws, json.dumps(digest_payload, ensure_ascii=False), 0.0)
                elif msg_type == "offline.upload.start":
                    if offline_upload is not None:
                        try:
                            offline_upload["fh"].close()
                        except Exception:
                            pass
                        Path(offline_upload["path"]).unlink(missing_ok=True)
                        offline_upload = None
                    rec_id = str(msg.get("id") or "").strip() or f"rec-{int(time.time())}"
                    expected_size = int(msg.get("size") or 0)
                    expected_crc_raw = msg.get("crc32")
                    expected_crc = int(expected_crc_raw) & 0xFFFFFFFF if expected_crc_raw is not None else None
                    tmp = tempfile.NamedTemporaryFile(prefix="heynote_off_", suffix=".wav", delete=False)
                    offline_upload = {
                        "id": rec_id,
                        "path": tmp.name,
                        "fh": tmp,
                        "bytes": 0,
                        "crc": 0,
                        "expected_size": expected_size,
                        "expected_crc": expected_crc,
                        "overflow": False,
                        "meta": dict(msg),
                    }
                    print(
                        f"[Walkie] 离线录音开始上传: id={rec_id}, expected_size={expected_size}",
                        flush=True,
                    )
                    self._enqueue_on_loop(
                        ws,
                        json.dumps({"type": "offline.upload.ready", "id": rec_id}, ensure_ascii=False),
                        0.0,
                    )
                elif msg_type == "offline.upload.cancel":
                    if offline_upload is not None:
                        try:
                            offline_upload["fh"].close()
                        except Exception:
                            pass
                        Path(offline_upload["path"]).unlink(missing_ok=True)
                        offline_upload = None
                elif msg_type == "offline.upload.end":
                    if offline_upload is None:
                        self._enqueue_on_loop(
                            ws,
                            json.dumps(
                                {
                                    "type": "offline.upload.ack",
                                    "id": str(msg.get("id") or ""),
                                    "ok": False,
                                    "error": "no_active_upload",
                                },
                                ensure_ascii=False,
                            ),
                            0.0,
                        )
                        continue
                    up = offline_upload
                    offline_upload = None
                    try:
                        up["fh"].flush()
                        up["fh"].close()
                    except Exception:
                        pass
                    wav_path = Path(up["path"])
                    rec_id = up["id"]
                    got_size = int(up["bytes"])
                    got_crc = int(up["crc"]) & 0xFFFFFFFF
                    exp_size = int(msg.get("size") if msg.get("size") is not None else up["expected_size"])
                    exp_crc_raw = msg.get("crc32") if msg.get("crc32") is not None else up["expected_crc"]
                    exp_crc = int(exp_crc_raw) & 0xFFFFFFFF if exp_crc_raw is not None else None
                    if up["overflow"]:
                        wav_path.unlink(missing_ok=True)
                        self._enqueue_on_loop(
                            ws,
                            json.dumps(
                                {"type": "offline.upload.ack", "id": rec_id, "ok": False, "error": "too_large"},
                                ensure_ascii=False,
                            ),
                            0.0,
                        )
                        continue
                    if got_size < 44 or (exp_size > 0 and got_size != exp_size):
                        wav_path.unlink(missing_ok=True)
                        self._enqueue_on_loop(
                            ws,
                            json.dumps(
                                {
                                    "type": "offline.upload.ack",
                                    "id": rec_id,
                                    "ok": False,
                                    "error": f"size_mismatch:{got_size}!={exp_size}",
                                },
                                ensure_ascii=False,
                            ),
                            0.0,
                        )
                        continue
                    if exp_crc is not None and got_crc != exp_crc:
                        wav_path.unlink(missing_ok=True)
                        self._enqueue_on_loop(
                            ws,
                            json.dumps(
                                {
                                    "type": "offline.upload.ack",
                                    "id": rec_id,
                                    "ok": False,
                                    "error": f"crc_mismatch:0x{got_crc:08X}!=0x{exp_crc:08X}",
                                },
                                ensure_ascii=False,
                            ),
                            0.0,
                        )
                        continue
                    meta = dict(up["meta"])
                    for k, v in msg.items():
                        if k != "type":
                            meta[k] = v
                    meta["id"] = rec_id
                    meta["verified_size"] = got_size
                    meta["verified_crc32"] = got_crc
                    threading.Thread(
                        target=self._safe_dispatch_offline,
                        args=(ws, meta, wav_path, device_id),
                        daemon=True,
                    ).start()
        except asyncio.TimeoutError:
            try:
                await ws.close(code=1008, reason="Hello timeout")
            except Exception:
                pass
        except json.JSONDecodeError:
            try:
                await ws.close(code=1008, reason="Invalid JSON")
            except Exception:
                pass
        except Exception as exc:
            disconnect_reason = type(exc).__name__
        finally:
            if offline_upload is not None:
                try:
                    offline_upload["fh"].close()
                except Exception:
                    pass
                Path(offline_upload["path"]).unlink(missing_ok=True)
                offline_upload = None
            if authed:
                _rio, _q, _task = self._detach_client(ws, device_id)
                if send_q is not None:
                    send_q.put_nowait(None)
                if writer_task is not None and not writer_task.done():
                    try:
                        await asyncio.wait_for(writer_task, timeout=0.5)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        writer_task.cancel()
                        try:
                            await writer_task
                        except (asyncio.CancelledError, Exception):
                            pass
                suffix = f" ({disconnect_reason})" if disconnect_reason else ""
                print(f"[Walkie] 设备已断开: {device_id}{suffix}", flush=True)

    def _safe_dispatch_action(self, action: str, payload: dict[str, object]) -> None:
        try:
            self._on_action(action, payload)
        except Exception as exc:
            print(f"[Walkie] 执行设备指令失败 ({action}): {exc}", flush=True)

    def _safe_dispatch_audio(
        self, audio: np.ndarray, intent: str, remote_io: WalkieRemoteAudioIO
    ) -> None:
        try:
            if self._on_audio is not None:
                self._on_audio(audio, intent, remote_io)
        except Exception as exc:
            print(f"[Walkie] 处理机身音频失败 ({intent}): {exc}", flush=True)

    def _safe_dispatch_offline(
        self, ws: Any, meta: dict[str, object], wav_path: Path, device_id: str = ""
    ) -> None:
        rec_id = str(meta.get("id") or "")
        ack: dict[str, object] = {"type": "offline.upload.ack", "id": rec_id, "ok": False}
        try:
            if self._on_offline_recording is None:
                ack["error"] = "offline_handler_disabled"
            else:
                res = self._on_offline_recording(meta, wav_path)
                if isinstance(res, dict):
                    ack.update(res)
                    ack["type"] = "offline.upload.ack"
                    ack["id"] = rec_id
                else:
                    ack["ok"] = True
        except Exception as exc:
            print(f"[Walkie] 处理离线录音失败 ({rec_id}): {exc}", flush=True)
            ack["ok"] = False
            ack["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass
        if ack.get("ok") and device_id:
            with self._clients_lock:
                info = self._device_info.get(device_id)
                if info is not None:
                    synced_val = ack.get("offline_synced")
                    if synced_val is None:
                        synced_val = ack.get("synced_today")
                    if synced_val is not None:
                        try:
                            info["offline_synced_today"] = int(synced_val)
                        except (TypeError, ValueError):
                            info["offline_synced_today"] = int(info.get("offline_synced_today") or 0) + 1
                    else:
                        info["offline_synced_today"] = int(info.get("offline_synced_today") or 0) + 1
                    info["last_seen"] = round(time.time(), 2)
            self._write_devices_snapshot(running=True)
        self.send_json_to(ws, ack)
