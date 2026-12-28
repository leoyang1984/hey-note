"""Streaming TTS providers: Doubao Seed-TTS 3.0 + local NeuTTS Mini 1 + macOS say fallback."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid

import httpx
import numpy as np
import sounddevice as sd
from websockets.sync.client import connect as ws_connect
from websockets.protocol import State

from .audio_bridge import BaseAudioIO
from .config import PROJECT_ROOT
from .performance import bound, playback, play_event

_OFFLINE_TTS_LOCK = threading.Lock()
_OFFLINE_TTS_PROVIDER: "NeuTTSStreamingTTS | None" = None


def register_offline_tts(provider: "NeuTTSStreamingTTS | None") -> None:
    """Register or clear the local neural TTS used before falling back to macOS ``say``."""
    global _OFFLINE_TTS_PROVIDER
    with _OFFLINE_TTS_LOCK:
        _OFFLINE_TTS_PROVIDER = provider


def speak_offline_say(
    text: str,
    cancel_event: threading.Event | None = None,
    audio_io: BaseAudioIO | None = None,
) -> bool:
    """Speak a short notice offline via registered local NeuTTS or macOS ``say``.

    Returns True if interrupted by ``cancel_event``, False otherwise.
    """
    ev = cancel_event if cancel_event is not None else threading.Event()
    if ev.is_set():
        return True
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    with _OFFLINE_TTS_LOCK:
        offline_provider = _OFFLINE_TTS_PROVIDER
    if offline_provider is not None:
        try:
            _spoken, interrupted = offline_provider.speak_stream(
                [cleaned], ev, audio_io=audio_io
            )
            return interrupted
        except Exception as exc:
            if ev.is_set():
                return True
            print(f"[TTS] Local NeuTTS offline fallback failed ({exc}); using macOS say.", flush=True)

    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.Popen(
            ["say", "-v", "Tingting", cleaned],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    try:
        while proc.poll() is None:
            if ev.wait(0.05):
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return True
        return False
    finally:
        if proc.poll() is None:
            proc.kill()


class DoubaoBidiWebSocketSession:
    """Connects to Doubao Seed-TTS 3.0 Bidirectional WebSocket in parallel with LLM startup."""

    def __init__(
        self,
        api_key: str,
        ws_url: str,
        model_id: str,
        sample_rate: int = 24000,
        open_timeout: float = 2.5,
    ) -> None:
        self._api_key = api_key
        self._ws_url = ws_url
        self._model_id = model_id
        self._sample_rate = sample_rate
        self._open_timeout = open_timeout
        self._ws = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._closed = False
        self.created_at = time.monotonic()
        self._thread = threading.Thread(target=self._connect_and_init, daemon=True)
        self._thread.start()

    def _connect_and_init(self) -> None:
        ws = None
        try:
            headers = {
                "X-Api-Key": self._api_key,
                "X-Request-Id": str(uuid.uuid4()),
            }
            ws = ws_connect(
                self._ws_url,
                additional_headers=headers,
                proxy=None,
                open_timeout=self._open_timeout,
                close_timeout=1.0,
            )
            if self._closed:
                return
            ws.send(
                json.dumps(
                    {
                        "event": "init",
                        "model_id": self._model_id,
                        "output_format": {"format": "pcm", "sample_rate": self._sample_rate},
                        "enable_subtitle": False,
                    }
                )
            )
            raw = ws.recv(timeout=self._open_timeout)
            msg = json.loads(raw)
            if msg.get("event") != "ready":
                raise RuntimeError("Doubao WS did not acknowledge init")
            with self._lock:
                if not self._closed:
                    self._ws, ws = ws, None
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()
            if ws is not None:
                self._close_socket(ws)

    def is_usable(self, max_age: float = 12.0) -> bool:
        with self._lock:
            if self._closed or time.monotonic() - self.created_at > max_age:
                return False
            if self._ready.is_set():
                return self._ws is not None and self._ws.state is State.OPEN
            return True

    def wait_ready(self, timeout: float = 3.5, cancel_event: threading.Event | None = None):
        if cancel_event is None:
            self._ready.wait(timeout)
        else:
            deadline = time.monotonic() + timeout
            while not cancel_event.is_set() and not self._ready.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._ready.wait(min(remaining, 0.05))
            if cancel_event.is_set():
                raise InterruptedError("Doubao WS wait cancelled")
        if self._error is not None:
            raise self._error
        with self._lock:
            ws = self._ws
        if ws is None or ws.state is not State.OPEN:
            raise RuntimeError("Doubao WS session closed or timed out")
        return ws

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            ws, self._ws = self._ws, None
        self._ready.set()
        if ws is not None:
            if wait:
                self._close_socket(ws)
            else:
                threading.Thread(target=self._close_socket, args=(ws,), daemon=True).start()

    @staticmethod
    def _close_socket(ws) -> None:
        try:
            ws.close()
        except Exception:
            pass


class DoubaoStreamingTTS:
    provider_name = "doubao"
    supports_bidi_ws = True

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        voice: str,
        sample_rate: int = 24000,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model_id = model_id
        self._voice = voice
        self._sample_rate = sample_rate
        encoded_voice = urllib.parse.quote(self._voice, safe="")
        self._endpoint = f"{self._base_url}/api/v3/text-to-speech/{encoded_voice}/streaming"
        ws_base = (
            self._base_url.replace("https://", "wss://").replace("http://", "ws://")
        )
        self._ws_url = f"{ws_base}/api/v3/text-to-speech/{encoded_voice}/streaming-input"
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
            trust_env=False,
        )

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        cleaned = voice.strip()
        if not cleaned or cleaned == self._voice:
            return
        self._voice = cleaned
        encoded_voice = urllib.parse.quote(self._voice, safe="")
        self._endpoint = f"{self._base_url}/api/v3/text-to-speech/{encoded_voice}/streaming"
        ws_base = (
            self._base_url.replace("https://", "wss://").replace("http://", "ws://")
        )
        self._ws_url = f"{ws_base}/api/v3/text-to-speech/{encoded_voice}/streaming-input"

    def close(self) -> None:
        self._client.close()

    def warmup(self) -> None:
        """Pre-establish keep-alive TCP/TLS connection to Doubao HTTP endpoint."""
        try:
            with self._client.stream("GET", self._base_url, timeout=5.0) as resp:
                resp.read()
        except Exception:
            pass

    def open_bidi_session(self) -> DoubaoBidiWebSocketSession:
        """Start connecting a Bidirectional WebSocket TTS session in the background."""
        return DoubaoBidiWebSocketSession(
            api_key=self._api_key,
            ws_url=self._ws_url,
            model_id=self._model_id,
            sample_rate=self._sample_rate,
        )

    def _fallback_say(self, text: str, cancel_event: threading.Event) -> bool:
        return speak_offline_say(text, cancel_event)

    @playback("ws")
    def speak_chunks_ws(
        self,
        chunks: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        bidi_session: DoubaoBidiWebSocketSession | None = None,
        on_text_sent: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """Real-time incremental Bidirectional WebSocket TTS streaming.
        Falls back cleanly to HTTP PCM streaming if WS fails before emitting audio.
        """
        buffered_chunks: list[str] = []
        sent_parts: list[str] = []
        got_audio = False
        interrupted = False
        if cancel_event.is_set():
            if bidi_session is not None:
                bidi_session.close(wait=False)
            return "", True

        if bidi_session is not None and not bidi_session.is_usable():
            bidi_session.close(wait=False)
            bidi_session = None

        play_event("ws_reuse_prepared" if bidi_session is not None else "ws_connect_on_demand")
        session = bidi_session or self.open_bidi_session()
        try:
            play_event("ws_wait_start")
            try:
                ws = session.wait_ready(timeout=1.2, cancel_event=cancel_event)
            finally:
                play_event("ws_wait_end")
        except Exception as exc:
            session.close(wait=False)
            if cancel_event.is_set():
                return "", True
            print(f"[TTS] 双向 WebSocket 连接失败 ({exc})，回退至 HTTP 流式。")
            play_event("fallback_http")
            return self.speak_stream(
                chunks,
                cancel_event,
                audio_io=audio_io,
                on_sentence_spoken=on_text_sent,
                on_first_audio=on_first_audio,
            )

        if cancel_event.is_set():
            session.close(wait=False)
            return "", True

        out_stream = None
        sender_done = threading.Event()
        sender_err: list[BaseException] = []

        def sender() -> None:
            try:
                for piece in chunks:
                    if cancel_event.is_set():
                        try:
                            ws.send(json.dumps({"event": "interrupt"}))
                        except Exception:
                            pass
                        return
                    text = piece.strip()
                    if not text:
                        continue
                    buffered_chunks.append(text)
                    play_event("tts_send")
                    ws.send(json.dumps({"event": "text", "content": text}))
                    sent_parts.append(text)
                    if on_text_sent is not None:
                        on_text_sent(text)
                if not cancel_event.is_set():
                    ws.send(json.dumps({"event": "close"}))
            except Exception as exc:
                if not cancel_event.is_set():
                    sender_err.append(exc)
            finally:
                sender_done.set()

        send_thread = threading.Thread(target=bound(sender), daemon=True)
        send_thread.start()

        carry = b""
        slice_bytes = int(self._sample_rate * 0.04) * 2
        progress_deadline = time.monotonic() + 8.0
        try:
            while True:
                if cancel_event.is_set():
                    interrupted = True
                    break
                if time.monotonic() >= progress_deadline:
                    raise TimeoutError("Doubao WS audio stalled")
                try:
                    raw = ws.recv(timeout=0.08)
                except TimeoutError:
                    if sender_done.is_set() and sender_err:
                        raise sender_err[0]
                    continue
                if isinstance(raw, bytes):
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    if cancel_event.is_set():
                        interrupted = True
                        break
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if not data:
                        continue
                    progress_deadline = time.monotonic() + 8.0
                    if not got_audio:
                        play_event("first_pcm")
                        got_audio = True
                        if on_first_audio is not None:
                            on_first_audio()
                        if audio_io is not None:
                            audio_io.begin_tts_playback()
                        else:
                            out_stream = sd.RawOutputStream(
                                samplerate=self._sample_rate,
                                channels=1,
                                dtype="int16",
                                blocksize=int(self._sample_rate * 0.04),
                            )
                            out_stream.start()
                        if cancel_event.is_set():
                            interrupted = True
                            break
                    if audio_io is not None:
                        audio_io.write_tts_pcm(data)
                        play_event("first_write")
                    elif out_stream is not None:
                        for offset in range(0, len(data), slice_bytes):
                            chunk = data[offset : offset + slice_bytes]
                            if cancel_event.is_set():
                                interrupted = True
                                break
                            out_stream.write(chunk)
                            play_event("first_write")
                        if interrupted:
                            break
                elif event == "final":
                    break
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao WS error: {obj}")

            if audio_io is not None and got_audio:
                if interrupted or cancel_event.is_set():
                    audio_io.stop_tts_playback()
                    interrupted = True
                else:
                    interrupted = audio_io.finish_tts_playback(cancel_event)
            elif out_stream is not None:
                try:
                    if interrupted or cancel_event.is_set():
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass
                out_stream = None
        except Exception as exc:
            if not cancel_event.is_set() and not got_audio:
                print(f"[TTS] 双向 WebSocket 合成异常 ({exc})，回退至 HTTP 流式。")
                if out_stream is not None:
                    try:
                        out_stream.close()
                    except Exception:
                        pass
                session.close(wait=False)
                send_thread.join(timeout=0.5)
                fallback_text = "".join(buffered_chunks).strip()
                if fallback_text:
                    play_event("fallback_http")
                    return self.speak_stream(
                        [fallback_text],
                        cancel_event,
                        audio_io=audio_io,
                        on_sentence_spoken=None,
                        on_first_audio=on_first_audio,
                    )
                return "", False
            if not cancel_event.is_set():
                print(f"[TTS] 双向 WebSocket 接收中断: {exc}")
            interrupted = True
            if audio_io is not None and got_audio:
                audio_io.stop_tts_playback()
        finally:
            if cancel_event.is_set():
                try:
                    ws.send(json.dumps({"event": "interrupt"}))
                except Exception:
                    pass
            session.close(wait=False)
            send_thread.join(timeout=1.0)
            if out_stream is not None:
                try:
                    out_stream.close()
                except Exception:
                    pass

        return "".join(sent_parts), interrupted

    def _put_item(
        self,
        q: queue.Queue[tuple[str, object]],
        item: tuple[str, object],
        cancel_event: threading.Event,
    ) -> bool:
        while not cancel_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _drain_queue(self, q: queue.Queue[tuple[str, object]]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def synthesize_pcm(self, text: str, timeout: float = 15.0) -> bytes:
        """Synthesize a short phrase to raw 24 kHz mono int16 LE PCM bytes (for local cue caching)."""
        cleaned = text.strip()
        if not cleaned:
            return b""
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": self._api_key,
            "X-Request-Id": str(uuid.uuid4()),
        }
        payload = {
            "text": cleaned,
            "model_id": self._model_id,
            "enable_subtitle": False,
            "output_format": {
                "format": "pcm",
                "sample_rate": self._sample_rate,
            },
        }
        out = bytearray()
        carry = b""
        with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=10.0, pool=10.0),
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Doubao TTS HTTP {resp.status_code}: {body}")
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        out.extend(data)
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao TTS error: {obj}")
        if not out:
            raise RuntimeError("Doubao TTS returned empty PCM audio")
        return bytes(out)

    def _iter_doubao_pcm(
        self,
        text: str,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": self._api_key,
            "X-Request-Id": str(uuid.uuid4()),
        }
        payload = {
            "text": text,
            "model_id": self._model_id,
            "enable_subtitle": False,
            "output_format": {
                "format": "pcm",
                "sample_rate": self._sample_rate,
            },
        }
        got_audio = False
        carry = b""
        play_event("tts_send")

        with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Doubao TTS HTTP {resp.status_code}: {body}")

            for raw_line in resp.iter_lines():
                if cancel_event.is_set():
                    return
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event = obj.get("event")
                if event == "audio" and isinstance(obj.get("audio"), str):
                    decoded = base64.b64decode(obj["audio"])
                    if not decoded:
                        continue
                    data = carry + decoded
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        play_event("first_pcm")
                        got_audio = True
                        yield data
                elif event == "error" or obj.get("error"):
                    raise RuntimeError(f"Doubao TTS stream error: {obj}")

        if not got_audio and not cancel_event.is_set():
            raise RuntimeError("Doubao TTS returned no audio chunks")

    @playback("http")
    def speak_stream(
        self,
        sentences: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        on_sentence_spoken: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """HTTP PCM streaming + producer-consumer prefetch queue (fallback path)."""
        if cancel_event.is_set():
            return "", True
        pcm_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=64)

        def producer() -> None:
            try:
                for sentence in sentences:
                    text = sentence.strip()
                    if not text:
                        continue
                    if cancel_event.is_set():
                        return
                    if not self._put_item(pcm_queue, ("sentence_start", text), cancel_event):
                        return
                    queued_audio = False
                    try:
                        for data in self._iter_doubao_pcm(text, cancel_event):
                            if not self._put_item(pcm_queue, ("pcm", data), cancel_event):
                                return
                            queued_audio = True
                    except Exception as exc:
                        if cancel_event.is_set():
                            return
                        if queued_audio:
                            self._put_item(pcm_queue, ("partial_failure", None), cancel_event)
                            return
                        if not self._put_item(pcm_queue, ("fallback", (text, str(exc))), cancel_event):
                            return
            finally:
                while not cancel_event.is_set():
                    try:
                        pcm_queue.put(("done", None), timeout=0.05)
                        return
                    except queue.Full:
                        continue

        prod_thread = threading.Thread(target=bound(producer), daemon=True)
        prod_thread.start()

        slice_bytes = int(self._sample_rate * 0.04) * 2
        spoken_parts: list[str] = []
        interrupted = False
        first_audio_fired = False

        if audio_io is not None:
            audio_io.begin_tts_playback()
            out_stream = None
        else:
            out_stream = sd.RawOutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(self._sample_rate * 0.04),
            )
            out_stream.start()

        try:
            while True:
                if cancel_event.is_set():
                    interrupted = True
                    break
                try:
                    kind, payload = pcm_queue.get(timeout=0.05)
                except queue.Empty:
                    if not prod_thread.is_alive():
                        break
                    continue
                if cancel_event.is_set():
                    interrupted = True
                    break

                if kind == "done":
                    break
                if kind == "partial_failure":
                    interrupted = True
                    break
                if kind == "sentence_start":
                    text = str(payload)
                    spoken_parts.append(text)
                    if on_sentence_spoken is not None:
                        on_sentence_spoken(text)
                    continue
                if kind == "fallback":
                    text, err = payload  # type: ignore[misc]
                    print(f"[TTS] Doubao unavailable ({err}); falling back to macOS say.")
                    play_event("fallback_say")
                    was_cut = self._fallback_say(str(text), cancel_event)
                    if was_cut or cancel_event.is_set():
                        interrupted = True
                        break
                    continue
                if kind == "pcm":
                    data = payload  # type: ignore[assignment]
                    assert isinstance(data, (bytes, bytearray))
                    if audio_io is not None:
                        if not first_audio_fired:
                            first_audio_fired = True
                            if on_first_audio is not None:
                                on_first_audio()
                        audio_io.write_tts_pcm(bytes(data))
                        play_event("first_write")
                    elif out_stream is not None:
                        for offset in range(0, len(data), slice_bytes):
                            chunk = bytes(data[offset : offset + slice_bytes])
                            if not chunk:
                                continue
                            if cancel_event.is_set():
                                interrupted = True
                                break
                            if not first_audio_fired:
                                first_audio_fired = True
                                if on_first_audio is not None:
                                    on_first_audio()
                            out_stream.write(chunk)
                            play_event("first_write")
                        if interrupted:
                            break

            if audio_io is not None:
                if interrupted or cancel_event.is_set():
                    audio_io.stop_tts_playback()
                    interrupted = True
                else:
                    interrupted = audio_io.finish_tts_playback(cancel_event)
        finally:
            self._drain_queue(pcm_queue)
            prod_thread.join(timeout=1.0)
            if out_stream is not None:
                try:
                    if interrupted or cancel_event.is_set():
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass

        return "".join(spoken_parts), interrupted


_CLAUSE_END_RE = re.compile(r"[。！？!?；;\n]")
_SOFT_BREAK_RE = re.compile(r"[，,：:]")


def _pop_next_clause(buf: str, *, final: bool = False) -> tuple[str | None, str]:
    """Extract the next natural spoken clause from an incremental text buffer."""
    if not buf:
        return None, ""
    m = _CLAUSE_END_RE.search(buf)
    if m:
        end = m.end()
        return buf[:end].strip(), buf[end:]
    if len(buf) >= 14:
        sm = _SOFT_BREAK_RE.search(buf, 8)
        if sm:
            end = sm.end()
            return buf[:end].strip(), buf[end:]
    if len(buf) >= 36:
        cut = buf.rfind(" ", 16, 36)
        end = cut if cut > 0 else 36
        return buf[:end].strip(), buf[end:]
    if final:
        return buf.strip(), ""
    return None, buf


def _float_to_pcm16_bytes(chunk: np.ndarray, src_sr: int, dst_sr: int) -> bytes:
    arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    if src_sr > 0 and dst_sr > 0 and src_sr != dst_sr and arr.size > 1:
        n_out = max(1, int(round(arr.size * (dst_sr / float(src_sr)))))
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    pcm = np.clip(arr, -1.0, 1.0)
    return (pcm * 32767.0).astype("<i2").tobytes()


class NeuTTSStreamingTTS:
    """Local on-device streaming TTS powered by ``neuphonic/neutts-mini-1``."""

    provider_name = "neutts"
    supports_bidi_ws = False

    def __init__(
        self,
        repo: str = "neuphonic/neutts-mini-1",
        language: str = "zh",
        speaker: str = "",
        neural_engine: str = "background",
        sample_rate: int = 24000,
        voices_dir: Path | None = None,
    ) -> None:
        self._repo = repo
        self._language = (language or "zh").strip()
        self._speaker = (speaker or "").strip()
        self._neural_engine = neural_engine if neural_engine in ("off", "background", "on") else "background"
        self._sample_rate = sample_rate
        self._voices_dir = Path(voices_dir) if voices_dir is not None else (PROJECT_ROOT / "assets" / "neutts_voices")
        self._custom_voices: set[str] = set()
        self._warned_missing_speakers: set[str] = set()
        self._model = None
        self._model_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._closed = False

    @property
    def voice(self) -> str:
        spk = self._speaker or "default"
        return f"neutts-{self._language}-{spk}"

    def set_voice(self, voice: str) -> None:
        cleaned = (voice or "").strip()
        if cleaned.startswith("neutts-"):
            parts = cleaned.split("-", 2)
            if len(parts) == 3:
                self._speaker = "" if parts[2] == "default" else parts[2]
                return
        self._speaker = "" if cleaned in ("", "default") else cleaned

    def open_bidi_session(self) -> None:
        return None

    def _load_custom_voices(self, model) -> None:
        if not self._voices_dir.is_dir():
            return
        add_voice = getattr(model, "add_voice", None)
        if not callable(add_voice):
            return
        for mtv_path in sorted(self._voices_dir.glob("*.mtv")):
            meta_path = mtv_path.with_suffix(".json")
            if not meta_path.is_file():
                print(f"[TTS] 跳过自定义音色 {mtv_path.name}: 缺少同名元数据 {meta_path.name}", flush=True)
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[TTS] 跳过自定义音色 {mtv_path.name}: 元数据解析失败 ({exc})", flush=True)
                continue
            transcript = str(meta.get("transcript", "")).strip()
            if not transcript:
                print(f"[TTS] 跳过自定义音色 {mtv_path.name}: 元数据缺少 transcript", flush=True)
                continue
            voice_name = str(meta.get("name", "")).strip() or mtv_path.stem
            voice_lang = str(meta.get("language", "")).strip() or self._language
            try:
                add_voice(voice_name, str(mtv_path), transcript, language=voice_lang)
                self._custom_voices.add(voice_name)
                print(f"[TTS] 已加载本地自定义音色: {voice_name}", flush=True)
            except Exception as exc:
                print(f"[TTS] 加载自定义音色 {voice_name} 失败: {exc}", flush=True)

    def _resolve_speaker(self, model) -> str | None:
        raw = self._speaker
        if not raw:
            return None
        builtins = set(getattr(model, "SPEAKERS", ()) or ())
        if raw in builtins or raw in self._custom_voices:
            return raw
        if raw not in self._warned_missing_speakers:
            self._warned_missing_speakers.add(raw)
            print(f"[TTS] 未找到音色 '{raw}'（内置或本地 .mtv），回退默认音色", flush=True)
        return None

    def _ensure_model(self):
        with self._model_lock:
            if self._closed:
                raise RuntimeError("NeuTTSStreamingTTS is closed")
            if self._model is not None:
                return self._model
            from neutts import NeuTTSMini

            model = NeuTTSMini(
                backbone_repo=self._repo,
                language=self._language,
                neural_engine=self._neural_engine,
                watermark=False,
                telemetry=False,
            )
            self._load_custom_voices(model)
            model.warmup()
            self._model = model
            return model

    def warmup(self) -> None:
        try:
            self._ensure_model()
        except Exception as exc:
            print(f"[TTS] NeuTTS warmup failed: {exc}", flush=True)

    def close(self) -> None:
        with self._model_lock:
            self._closed = True
            model, self._model = self._model, None
        if model is not None:
            try:
                model.close()
            except Exception:
                pass

    def _iter_pcm(self, text: str, cancel_event: threading.Event) -> Iterator[bytes]:
        if cancel_event.is_set():
            return
        model = self._ensure_model()
        src_sr = int(getattr(model, "sample_rate", self._sample_rate) or self._sample_rate)
        speaker = self._resolve_speaker(model)
        got_audio = False
        with self._infer_lock:
            stream = model.infer_stream(text, speaker=speaker, language=self._language)
            try:
                for chunk in stream:
                    if cancel_event.is_set():
                        break
                    data = _float_to_pcm16_bytes(chunk, src_sr, self._sample_rate)
                    if data:
                        if not got_audio:
                            play_event("first_pcm")
                            got_audio = True
                        yield data
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    def synthesize_pcm(
        self, text: str, timeout: float = 15.0, cancel_event: threading.Event | None = None
    ) -> bytes:
        del timeout
        cleaned = (text or "").strip()
        if not cleaned:
            return b""
        ev = cancel_event if cancel_event is not None else threading.Event()
        parts = list(self._iter_pcm(cleaned, ev))
        return b"".join(parts)

    @staticmethod
    def _put_item(
        pcm_queue: "queue.Queue[tuple[str, object]]",
        item: tuple[str, object],
        cancel_event: threading.Event,
    ) -> bool:
        while not cancel_event.is_set():
            try:
                pcm_queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    @staticmethod
    def _drain_queue(pcm_queue: "queue.Queue[tuple[str, object]]") -> None:
        while True:
            try:
                pcm_queue.get_nowait()
            except queue.Empty:
                return

    @playback("neutts")
    def speak_stream(
        self,
        sentences: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        on_sentence_spoken: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """Local streaming synthesis + producer-consumer playback with Barge-in."""
        if cancel_event.is_set():
            return "", True
        pcm_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=64)

        def producer() -> None:
            try:
                for sentence in sentences:
                    text = (sentence or "").strip()
                    if not text:
                        continue
                    if cancel_event.is_set():
                        return
                    if not self._put_item(pcm_queue, ("sentence_start", text), cancel_event):
                        return
                    queued_audio = False
                    try:
                        for data in self._iter_pcm(text, cancel_event):
                            if not self._put_item(pcm_queue, ("pcm", data), cancel_event):
                                return
                            queued_audio = True
                    except Exception as exc:
                        if cancel_event.is_set():
                            return
                        if queued_audio:
                            self._put_item(pcm_queue, ("partial_failure", None), cancel_event)
                            return
                        if not self._put_item(pcm_queue, ("error", str(exc)), cancel_event):
                            return
            finally:
                while not cancel_event.is_set():
                    try:
                        pcm_queue.put(("done", None), timeout=0.05)
                        return
                    except queue.Full:
                        continue

        prod_thread = threading.Thread(target=bound(producer), daemon=True)
        prod_thread.start()

        slice_bytes = int(self._sample_rate * 0.04) * 2
        spoken_parts: list[str] = []
        interrupted = False
        first_audio_fired = False
        first_error: str | None = None

        if audio_io is not None:
            audio_io.begin_tts_playback()
            out_stream = None
        else:
            out_stream = sd.RawOutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(self._sample_rate * 0.04),
            )
            out_stream.start()

        try:
            while True:
                if cancel_event.is_set():
                    interrupted = True
                    break
                try:
                    kind, payload = pcm_queue.get(timeout=0.05)
                except queue.Empty:
                    if not prod_thread.is_alive():
                        break
                    continue
                if cancel_event.is_set():
                    interrupted = True
                    break
                if kind == "done":
                    break
                if kind == "partial_failure":
                    interrupted = True
                    break
                if kind == "error":
                    first_error = str(payload)
                    break
                if kind == "sentence_start":
                    text = str(payload)
                    spoken_parts.append(text)
                    if on_sentence_spoken is not None:
                        on_sentence_spoken(text)
                    continue
                if kind == "pcm":
                    data = payload
                    assert isinstance(data, (bytes, bytearray))
                    if audio_io is not None:
                        if not first_audio_fired:
                            first_audio_fired = True
                            if on_first_audio is not None:
                                on_first_audio()
                        audio_io.write_tts_pcm(bytes(data))
                        play_event("first_write")
                    elif out_stream is not None:
                        for offset in range(0, len(data), slice_bytes):
                            chunk = bytes(data[offset : offset + slice_bytes])
                            if not chunk:
                                continue
                            if cancel_event.is_set():
                                interrupted = True
                                break
                            if not first_audio_fired:
                                first_audio_fired = True
                                if on_first_audio is not None:
                                    on_first_audio()
                            out_stream.write(chunk)
                            play_event("first_write")
                        if interrupted:
                            break

            if audio_io is not None:
                if interrupted or cancel_event.is_set() or first_error is not None:
                    audio_io.stop_tts_playback()
                    interrupted = interrupted or cancel_event.is_set()
                else:
                    interrupted = audio_io.finish_tts_playback(cancel_event)
        finally:
            self._drain_queue(pcm_queue)
            prod_thread.join(timeout=1.0)
            if out_stream is not None:
                try:
                    if interrupted or cancel_event.is_set() or first_error is not None:
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass

        if first_error is not None:
            raise RuntimeError(first_error)
        return "".join(spoken_parts), interrupted

    def speak_chunks_ws(
        self,
        chunks: Iterable[str],
        cancel_event: threading.Event,
        audio_io: BaseAudioIO | None = None,
        bidi_session: object | None = None,
        on_text_sent: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[str, bool]:
        """Adapt token-stream chunks into clause-level local NeuTTS streaming."""
        if bidi_session is not None:
            close_fn = getattr(bidi_session, "close", None)
            if callable(close_fn):
                try:
                    close_fn(wait=False)
                except TypeError:
                    close_fn()
        if cancel_event.is_set():
            return "", True

        def _clause_gen() -> Iterator[str]:
            buf = ""
            for piece in chunks:
                if cancel_event.is_set():
                    return
                if not piece:
                    continue
                buf += piece
                while True:
                    clause, rest = _pop_next_clause(buf, final=False)
                    if clause is None:
                        break
                    buf = rest
                    if clause:
                        yield clause
            if not cancel_event.is_set() and buf.strip():
                clause, _ = _pop_next_clause(buf, final=True)
                if clause:
                    yield clause

        return self.speak_stream(
            _clause_gen(),
            cancel_event,
            audio_io=audio_io,
            on_sentence_spoken=on_text_sent,
            on_first_audio=on_first_audio,
        )
