"""Opt-in, bounded turn telemetry. Never pass utterances, arguments or error text."""

from __future__ import annotations

from collections import Counter, deque
from contextvars import ContextVar, copy_context
from functools import wraps
import math
import queue
import secrets
import threading
import time

_MODES = frozenset("wake listen followup dictate note remote text fallback".split())
_ENDS = frozenset("complete failed timeout cancelled empty".split())
_EVENTS = frozenset(
    """
capture_open mic_ready vad_return manual_end remote_ready fallback_ready worker_start stt_wait stt_decode
stt_done route_start route_local route_agent model_start model_request model_content model_tool model_return
tool_start tool_ok tool_failed tool_confirm cache_start ws_start http_start tts_send
ws_reuse_prepared ws_connect_on_demand ws_wait_start ws_wait_end
ha_lock_start ha_lock_acquired ha_auth_start ha_auth_refresh ha_auth_end ha_state_start ha_state_end
ha_already_satisfied ha_request_start ha_request_end ha_request_read_timeout
ha_poll ha_first_match ha_steady_start ha_reverted ha_confirmed ha_confirm_timeout
first_pcm first_write playback_end playback_stop fallback_http fallback_say fallback_tone
cancel_request stop_return error ready_next
""".split()
)
_current = ContextVar("hey_note_capture", default=None)
_play = ContextVar("hey_note_play", default=None)
_tool = ContextVar("hey_note_tool", default=None)


def bound(fn):
    """Carry the capture into this one sender/producer, never into the next turn."""
    if _current.get() is None:
        return fn
    context = copy_context()
    return lambda: context.run(fn)


def empty_input():
    c = _current.get()
    if c:
        c.finish("empty")


def mark(event: str, index: int = 0) -> None:
    trace = _current.get()
    if trace is not None:
        trace.mark(event, index)


def tool_event(name: str) -> None:
    index = _tool.get()
    if index is not None:
        mark(name, index)


class Capture:
    """One producer-side span. finish seals it before handing it to the consumer."""

    def __init__(self, session, mode, turn, parent):
        self.session = session
        self.id = secrets.token_hex(6)
        self.parent = parent
        self.mode = mode if mode in _MODES else "text"
        self.turn = self.initial_turn = turn
        self.start = session.clock()
        self.lock = threading.Lock()
        self.events = []
        self.counters = Counter()
        self.mic = {}
        self.overflow = 0
        self.end = None
        self.status = "complete"
        self.cancelling = False
        self.mark("capture_open")

    def mark(self, event, index=0):
        if event not in _EVENTS or type(index) is not int:
            return
        with self.lock:
            if self.end is not None or self.session.closed.is_set():
                return
            if len(self.events) >= 192:
                self.overflow += 1
                return
            if event == "cancel_request":
                self.cancelling = True
            if event in ("error", "tool_failed"):
                self.status = "failed"
            self.events.append((event, self.session.clock() - self.start, index))

    def number(self, group):
        with self.lock:
            self.counters[group] += 1
            return self.counters[group]

    def finish(self, status=None):
        with self.lock:
            if self.end is not None or self.session.closed.is_set():
                return
            if self.cancelling and status is None:
                return  # the interrupting thread owns stop_return and seals the capture
            self.end = self.session.clock() - self.start
            if status in _ENDS:
                self.status = status
            if not self.session.closed.is_set():
                try:
                    self.session.pending.put_nowait(self)
                except queue.Full:
                    self.session.dropped += 1

    def summarize(self):
        events = self.events
        times = {(name, i): t for name, t, i in events}
        missing = []
        pending_on_cancel = []
        metrics = {"total": self.end}

        def span(key, start, end, i=0, required=False):
            a, b = times.get((start, i)), times.get((end, i))
            if a is not None and b is not None:
                metrics[key] = b - a
            elif required:
                if self.status == "cancelled" and a is not None:
                    pending_on_cancel.append([end, i])
                else:
                    missing.append(end if b is None else start)

        boundary = next(
            (
                k
                for k in ("vad_return", "manual_end", "remote_ready", "fallback_ready")
                if (k, 0) in times
            ),
            None,
        )
        if boundary:
            span("capture_to_endpoint", "mic_ready", boundary)
        if boundary and self.status != "empty":
            span("dispatch", boundary, "worker_start", required=True)
        if ("stt_wait", 0) in times:
            span("stt_lock", "stt_wait", "stt_decode", required=True)
            span("stt_decode", "stt_decode", "stt_done", required=True)
        if ("route_start", 0) in times:
            decision = "route_agent" if ("route_agent", 0) in times else "route_local"
            span("route", "route_start", decision, required=True)
        if self.status == "complete" and boundary in ("manual_end", "vad_return"):
            if ("stt_done", 0) not in times:
                missing.append("stt_done")
        path = "silent"
        if (
            self.status == "complete"
            and self.mode in ("listen", "followup", "dictate", "note")
            and not boundary
        ):
            missing.append("endpoint")
        if (
            self.status == "complete"
            and self.mode in ("listen", "followup")
            and ("route_start", 0) not in times
        ):
            missing.append("route_start")
        for event, t, i in events:
            if event == "model_start":
                if i == 1:
                    a = times.get(("route_agent", 0))
                    if a is not None:
                        metrics["route_to_model"] = t - a
                span(f"model_{i}_prepare", event, "model_request", i)
                span(f"model_{i}_request_to_content", "model_request", "model_content", i)
                span(f"model_{i}_content", event, "model_content", i)
                span(f"model_{i}_tool", event, "model_tool", i)
                span(f"model_{i}_first_return", event, "model_return", i, True)
            elif event == "tool_start":
                result = next(
                    (
                        r
                        for r in ("tool_ok", "tool_failed", "tool_confirm")
                        if (r, i) in times
                    ),
                    None,
                )
                if result:
                    span(f"tool_{i}", event, result, i)
                else:
                    if self.status == "cancelled":
                        pending_on_cancel.append(["tool_result", i])
                    else:
                        missing.append("tool_result")
                if ("ha_lock_start", i) in times:
                    prefix = f"tool_{i}_ha_"
                    for key, start, end in (
                        ("lock", "ha_lock_start", "ha_lock_acquired"),
                        ("auth", "ha_auth_start", "ha_auth_end"),
                        ("initial_state", "ha_state_start", "ha_state_end"),
                        ("request", "ha_request_start", "ha_request_end"),
                        ("first_match_after_request", "ha_request_end", "ha_first_match"),
                        ("match_to_last_window", "ha_first_match", "ha_steady_start"),
                        ("observed_stability", "ha_steady_start", "ha_confirmed"),
                        ("send_to_confirm", "ha_request_start", "ha_confirmed"),
                    ):
                        span(prefix + key, start, end, i)
                    end = "ha_confirmed" if ("ha_confirmed", i) in times else result
                    if end is not None and ("ha_poll", i) in times:
                        span(prefix + "polling", "ha_request_end", end, i)
            elif event in ("cache_start", "ws_start", "http_start"):
                path = event.split("_")[0]
                span(f"play_{i}_pcm", event, "first_pcm", i)
                span(f"play_{i}_write", event, "first_write", i)
                span(f"play_{i}_synthesis", "tts_send", "first_pcm", i)
                if event == "ws_start":
                    span(f"play_{i}_ws_wait", "ws_wait_start", "ws_wait_end", i)
                    span(f"play_{i}_ws_ready_to_send", "ws_wait_end", "tts_send", i)
                if not any((e, i) in times for e in ("playback_end", "playback_stop")):
                    if self.status == "cancelled":
                        pending_on_cancel.append(["playback_end", i])
                    else:
                        missing.append("playback_end")
                if self.status == "complete" and not any(
                    (e, i) in times
                    for e in (
                        "fallback_http",
                        "fallback_say",
                        "fallback_tone",
                        "playback_stop",
                    )
                ):
                    for e in ("first_pcm", "first_write"):
                        if (e, i) not in times:
                            missing.append(e)
            elif event == "first_write" and "capture_to_first_write" not in metrics:
                metrics["capture_to_first_write"] = t
                if boundary:
                    metrics["endpoint_to_first_write"] = t - times[boundary, 0]
        span("stop_request", "cancel_request", "stop_return")
        if self.overflow:
            missing.append("event_overflow")
        return dict(
            capture_id=self.id,
            parent_id=self.parent,
            mode=self.mode,
            turn_ids=[self.initial_turn, self.turn],
            path=path,
            status=self.status,
            mic=self.mic.copy(),
            missing=sorted(set(missing)),
            pending_on_cancel=pending_on_cancel,
            overflow=self.overflow,
            ms={k: round(v / 1e6, 3) for k, v in metrics.items()},
            events=[[round(t / 1e6, 3), k, i] for k, t, i in events]
            + [[round(self.end / 1e6, 3), self.status, 0]],
        )


class _Session:
    def __init__(self, clock):
        self.clock = clock
        self.pending = queue.Queue(maxsize=128)
        self.rows = deque(maxlen=200)
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.dropped = self.evicted = 0
        self.active = None
        threading.Thread(target=self._consume, name="turn-metrics", daemon=True).start()

    def _consume(self):
        while True:
            try:
                trace = self.pending.get(timeout=0.2)
            except queue.Empty:
                if self.closed.is_set():
                    return
                continue
            try:
                row = trace.summarize()
                with self.lock:
                    if not self.closed.is_set():
                        self.evicted += int(len(self.rows) == self.rows.maxlen)
                        self.rows.append(row)
            except Exception:
                self.dropped += 1
            finally:
                self.pending.task_done()


class TurnMonitor:
    def __init__(self, clock=time.monotonic_ns):
        self.clock = clock
        self.session = None
        self.lock = threading.RLock()

    @property
    def enabled(self):
        return self.session is not None

    def enable(self, enabled):
        with self.lock:
            if enabled == self.enabled:
                return
            if enabled:
                self.session = _Session(self.clock)
            else:
                s, self.session = self.session, None
                s.closed.set()
                s.active = None
                with s.lock:
                    s.rows.clear()

    def begin(self, mode, turn):
        if self.session is None:
            return
        with self.lock:
            s = self.session
            if s is None:
                return
            parent = s.active
            if parent is not None and parent.end is None:
                if parent is _current.get():
                    parent.mark("ready_next")
                    parent.finish()
                else:
                    parent.finish("cancelled")
            linked = parent and (
                parent is _current.get()
                or parent.cancelling
                or (parent.mode == "wake" and mode in ("listen", "dictate", "note"))
            )
            s.active = Capture(s, mode, turn, parent.id if linked else None)

    def active(self):
        s = self.session
        return s.active if s else None

    def event(self, name):
        c = self.active()
        if c:
            c.mark(name)

    def interrupt(self):
        c = self.active()
        if c and c.end is None:
            c.mark("cancel_request")
            return c
        return None

    def dispatch(self, turn, boundary):
        if self.session is None:
            return
        with self.lock:
            if self.session is None:
                return
            if boundary in ("vad_return", "manual_end"):
                c = self.active()
                if not c or c.end is not None or c.turn != turn - 1:
                    return  # enabled mid-capture
                c.turn = turn
            else:
                self.begin(
                    {"remote_ready": "remote", "fallback_ready": "fallback"}.get(
                        boundary, "text"
                    ),
                    turn,
                )
                c = self.active()
            if boundary:
                c.mark(boundary)

    def finish(self, status, turn=None):
        c = self.active()
        if c and (turn is None or c.turn == turn):
            c.finish(status)

    @property
    def count(self):
        s = self.session
        return len(s.rows) if s else 0

    def snapshot(self):
        """Consumer/UI only. No audio producer waits for a report."""
        s = self.session
        if not s:
            return {"turns": [], "groups": [], "dropped": 0, "evicted": 0}
        s.pending.join()
        with s.lock:
            rows = list(s.rows)
        groups = []
        for path, status in sorted({(r["path"], r["status"]) for r in rows}):
            group = [r for r in rows if (r["path"], r["status"]) == (path, status)]
            values = sorted(r["ms"]["total"] for r in group)
            groups.append(
                dict(
                    path=path,
                    status=status,
                    n=len(group),
                    p50_ms=values[(len(values) - 1) // 2],
                    p95_ms=values[math.ceil(0.95 * len(values)) - 1],
                )
            )
        return dict(
            schema=1,
            groups=groups,
            turns=rows,
            dropped=s.dropped,
            evicted=s.evicted,
            timing="monotonic ms from capture; first_write is software only",
            acoustic_onset_ms=None,
            event_columns=["ms", "event", "index"],
        )

    def stamp(self, samples, stream, position):
        c = self.active()
        if (
            c
            and c.end is None
            and c.mode in ("listen", "dictate", "note", "followup")
            and c.turn == c.initial_turn
        ):
            return samples, c, stream, position, self.clock()
        return samples

    def received(self, item, dropped=False):
        if not isinstance(item, tuple):
            return item
        samples, c, stream, position, arrival = item
        now = self.clock()
        with c.lock:
            if c.end is None and not c.session.closed.is_set():
                m = c.mic
                if dropped:
                    m["dropped"] = m.get("dropped", 0) + 1
                    return samples
                m.setdefault("first_sample", position)
                m.setdefault("first_arrival_ms", round((arrival - c.start) / 1e6, 3))
                m["stream"] = stream
                m["last_sample_exclusive"] = position + len(samples)
                m["last_arrival_ms"] = round((arrival - c.start) / 1e6, 3)
                m["last_dequeue_ms"] = round((now - c.start) / 1e6, 3)
                m["max_queue_ms"] = max(
                    m.get("max_queue_ms", 0), round((now - arrival) / 1e6, 3)
                )
                m.setdefault("dropped", 0)
                m["blocks"] = m.get("blocks", 0) + 1
        return samples


def worker(turn_arg):
    """Bind only the outer worker. Nested local, agent and cue calls share its trace."""

    def decorate(fn):
        @wraps(fn)
        def wrapped(self, *args, **kwargs):
            monitor = getattr(self, "performance", None)
            if not monitor or not monitor.enabled or _current.get() is not None:
                return fn(self, *args, **kwargs)
            turn = kwargs.get(
                "turn_id", args[turn_arg] if len(args) > turn_arg else None
            )
            c = monitor.active()
            if not c or c.turn != turn or c.end is not None:
                return fn(self, *args, **kwargs)
            token = _current.set(c)
            try:
                c.mark("worker_start")
                return fn(self, *args, **kwargs)
            except Exception:
                c.mark("error")
                raise
            finally:
                c.finish()
                _current.reset(token)

        return wrapped

    return decorate


def action(fn, *args, **kwargs):
    c = _current.get()
    if not c:
        return fn(*args, **kwargs)
    i = c.number("tool")
    c.mark("tool_start", i)
    token = _tool.set(i)
    try:
        result = fn(*args, **kwargs)
    except Exception:
        c.mark("tool_failed", i)
        raise
    finally:
        _tool.reset(token)
    if isinstance(result, dict) and result.get("needs_confirmation"):
        c.mark("tool_confirm", i)
    else:
        ok = result.get("ok", True) if isinstance(result, dict) else result
        if isinstance(ok, tuple) and ok:
            ok = ok[0]
        c.mark("tool_failed" if ok is False else "tool_ok", i)
    return result


def measured_action(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        return action(fn, *args, **kwargs)

    return wrapped


def playback(kind):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            c = _current.get()
            if not c:
                return fn(*args, **kwargs)
            i = c.number("play")
            token = _play.set((i, set()))
            c.mark(kind + "_start", i)
            try:
                result = fn(*args, **kwargs)
                if kind == "cache" and not result[0]:
                    play_event("fallback_tone")
                c.mark("playback_stop" if result[1] else "playback_end", i)
                return result
            except Exception:
                c.mark("playback_stop", i)
                raise
            finally:
                _play.reset(token)

        return wrapped

    return decorate


def play_event(name):
    info = _play.get()
    if info and name not in info[1]:
        info[1].add(name)
        mark(name, info[0])
