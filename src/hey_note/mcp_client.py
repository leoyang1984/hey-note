"""Hardened pure-stdlib stdio JSON-RPC 2.0 MCP client for hey-note."""

from __future__ import annotations

from collections import deque
import json
import os
import subprocess
import threading
from typing import Any


class StdioMCPClient:
    """Connects to a local MCP server over stdio JSON-RPC 2.0 (zero external dependencies).

    Features:
    - Continuous daemon stderr draining to prevent 64KB pipe deadlocks.
    - Configurable request timeout and output size limit (avoids chopping JSON payloads).
    - Automatic single restart when child exits unexpectedly.
    - Clean child termination on timeout to prevent JSON-RPC ID desynchronization.
    """

    def __init__(
        self,
        name: str,
        command: list[str],
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
        max_output_chars: int = 16000,
    ) -> None:
        if not command or not all(isinstance(c, str) and c for c in command):
            raise ValueError(f"Invalid MCP command for server {name!r}")
        self.name = name
        self.command = list(command)
        self._env = env
        self._timeout = max(1.0, float(timeout))
        self._max_output_chars = max(1000, int(max_output_chars))
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=30)
        self._lock = threading.Lock()
        self._next_id = 1
        self._closed = False

    def _spawn_and_init_locked(self) -> None:
        self._terminate_proc_locked()
        self._closed = False
        self._stderr_tail.clear()
        merged_env: dict[str, str] = {}
        for key in (
            "PATH", "HOME", "TMPDIR", "USER", "LOGNAME", "SHELL", "LANG",
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "all_proxy", "no_proxy",
            "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS",
        ):
            val = os.environ.get(key)
            if val:
                merged_env[key] = val
        for key, val in os.environ.items():
            if key.startswith("LC_") and val:
                merged_env[key] = val
        if self._env:
            merged_env.update({str(k): str(v) for k, v in self._env.items()})
        proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=merged_env,
            start_new_session=True,
        )
        self._proc = proc
        if proc.stderr is not None:
            threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                daemon=True,
            ).start()
        self._request_locked(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "hey-note", "version": "0.2.0"},
            },
        )
        self._notify_locked("notifications/initialized", {})

    def _drain_stderr(self, stream) -> None:
        try:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    self._stderr_tail.append(stripped[:240])
        except Exception:
            pass

    def _terminate_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    import signal
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def start(self) -> None:
        with self._lock:
            self._spawn_and_init_locked()

    def _notify_locked(self, method: str, params: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _request_locked(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None or proc.poll() is not None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")

        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        result_holder: dict[str, Any] = {}
        err_holder: list[Exception] = []

        def _read_until_match() -> None:
            try:
                while True:
                    line = proc.stdout.readline()  # type: ignore[union-attr]
                    if not line:
                        err_holder.append(RuntimeError(f"MCP server {self.name!r} closed stdout"))
                        return
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("id") == req_id:
                        result_holder["obj"] = obj
                        return
            except Exception as exc:
                err_holder.append(exc)

        reader = threading.Thread(target=_read_until_match, daemon=True)
        reader.start()
        reader.join(timeout=self._timeout)
        if reader.is_alive():
            # Terminate the child so stale replies can never desync future request IDs.
            self._terminate_proc_locked()
            raise TimeoutError(f"MCP server {self.name!r} timed out on {method} ({self._timeout:.0f}s)")
        if err_holder:
            raise err_holder[0]
        resp = result_holder.get("obj") or {}
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        res = resp.get("result")
        return res if isinstance(res, dict) else {"value": res}

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"MCP server {self.name!r} is closed")
            if self._proc is None or self._proc.poll() is not None:
                self._spawn_and_init_locked()
            try:
                return self._request_locked(method, params)
            except TimeoutError:
                # Never retry a timed-out request (avoids double timeout & duplicate side effects).
                raise
            except (BrokenPipeError, OSError, RuntimeError) as exc:
                if self._closed:
                    raise
                if "MCP error on" in str(exc):
                    raise
                # Single transparent restart if the child crashed between calls.
                self._spawn_and_init_locked()
                return self._request_locked(method, params)

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        raw_tools = res.get("tools") or []
        return [t for t in raw_tools if isinstance(t, dict) and t.get("name")]

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        is_error = bool(res.get("isError", False))
        parts: list[str] = []
        raw_content = res.get("content") or []
        if isinstance(raw_content, list):
            for item in raw_content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
        if not parts and "structuredContent" in res:
            parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
        text = "\n".join(parts).strip()
        truncated = False
        if len(text) > self._max_output_chars:
            text = text[: self._max_output_chars]
            truncated = True
        out: dict[str, Any] = {"ok": not is_error, "content": text}
        if truncated:
            out["truncated"] = True
        return out

    def stderr_summary(self) -> str:
        return "\n".join(self._stderr_tail)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._terminate_proc_locked()
